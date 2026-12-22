"""YouTube chapters and highlight clips, chosen by the AI from a timed transcript.

Both read <name>_segments.json (timed segments) and ask the model for JSON.
Whatever the model answers is checked against the real timeline: chapter
times are clamped, sorted and spaced the way YouTube requires, and clip
bounds are snapped to segment boundaries so a clip never starts or ends
mid-sentence.
"""
import json
import os
import re
import subprocess

from audiobaked import analysis
from audiobaked import subtitles
MIN_CHAPTER_GAP = 10  # YouTube: chapters at least 10 s long
MAX_CHAPTERS = 30

CHAPTERS_PROMPT = """You write YouTube chapters for a video from its timed transcript.

Each transcript line starts with its time as [m:ss] or [h:mm:ss]. Find where the
topic changes and give each part a short, specific title (2-6 words, no emoji, no
numbering), in the same language as the transcript. {scope}

Reply with only JSON: {{"chapters": [{{"start": "m:ss", "title": "..."}}]}}
Use times that appear in the transcript."""

CLIPS_PROMPT = """You pick the best moments of a video to post as short clips (reels, shorts).

Each transcript line starts with its time as [m:ss] or [h:mm:ss]. Choose up to {count}
self-contained moments of {min_len}-{max_len} seconds that would grab attention on
their own: a strong opinion, a surprising fact, a story with a payoff, a clear tip,
a funny exchange. Each must make sense without the rest of the video and must start
at the beginning of a sentence.

Reply with only JSON:
{{"clips": [{{"start": "m:ss", "end": "m:ss", "title": "short hook title",
             "reason": "why it works", "score": 1-10}}]}}
Write titles in the same language as the transcript."""


def fmt_ts(seconds):
    seconds = max(0, int(seconds))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02}:{s:02}" if h else f"{m}:{s:02}"


def parse_ts(value):
    """'1:02:03', '2:03', '75', 75 -> seconds (float). None if unreadable."""
    if isinstance(value, (int, float)):
        return float(value)
    parts = str(value or "").strip().strip("[]").split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if not 1 <= len(nums) <= 3:
        return None
    total = 0.0
    for n in nums:
        total = total * 60 + n
    return total


def timed_transcript(segments, mapping=None):
    mapping = mapping or {}
    lines = []
    for s in segments:
        text = str(s.get("text", "")).strip()
        if text:
            speaker = s.get("speaker")
            who = f"{mapping.get(speaker, speaker)}: " if speaker else ""
            lines.append(f"[{fmt_ts(s['start'])}] {who}{text}")
    return "\n".join(lines)


def _json(reply, key):
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    items = data.get(key) if isinstance(data, dict) else None
    return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []


def duration(segments):
    return max((float(s["end"]) for s in segments), default=0.0)


# --- chapters -------------------------------------------------------------

def normalize_chapters(chapters, total):
    """Sorted, inside the video, first at 0:00, at least MIN_CHAPTER_GAP apart."""
    clean = []
    for c in chapters:
        start = parse_ts(c.get("start"))
        title = re.sub(r"\s+", " ", str(c.get("title") or "")).strip()[:100]
        if start is None or not title or start < 0 or (total and start >= total):
            continue
        clean.append((start, title))
    clean.sort()
    out = []
    for start, title in clean:
        if not out:
            out.append((0.0, title))
        elif start - out[-1][0] >= MIN_CHAPTER_GAP and title != out[-1][1]:
            out.append((start, title))
    if total and out and total - out[-1][0] < MIN_CHAPTER_GAP and len(out) > 1:
        out.pop()
    return [{"start": s, "title": t} for s, t in out[:MAX_CHAPTERS]]


def make_chapters(segments, client, model=None, chunk_chars=None, mapping=None, log=print):
    model = model or analysis.default_model()
    text = timed_transcript(segments, mapping)
    if not text:
        raise ValueError("The transcript is empty.")
    chunks = analysis.chunk_text(text, chunk_chars or analysis.default_chunk_chars())
    found = []
    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            log(f"Chapters: part {i}/{len(chunks)}...")
            scope = (f"This is part {i} of {len(chunks)} of the video; give chapters for this part only"
                     + (" (the first starts at the first line)." if i == 1 else "."))
        else:
            scope = "The first chapter starts at 0:00. Aim for one chapter every few minutes."
        found += _json(analysis.chat(client, model, CHAPTERS_PROMPT.format(scope=scope), chunk), "chapters")
    return normalize_chapters(found, duration(segments))


def chapters_text(chapters):
    return "".join(f"{fmt_ts(c['start'])} {c['title']}\n" for c in chapters)


# --- clips ----------------------------------------------------------------

def snap_clip(start, end, segments, min_len, max_len):
    """Clip bounds on segment edges: start where a segment starts, end where one ends,
    lengthened or shortened (by whole segments) to fit [min_len, max_len]."""
    segs = sorted((float(s["start"]), float(s["end"])) for s in segments if str(s.get("text", "")).strip())
    if not segs or end <= start:
        return None
    first = next((i for i, (a, b) in enumerate(segs) if b > start), len(segs) - 1)
    last = next((i for i in range(len(segs) - 1, -1, -1) if segs[i][0] < end), first)
    last = max(last, first)
    while segs[last][1] - segs[first][0] < min_len and last + 1 < len(segs):
        last += 1
    while segs[last][1] - segs[first][0] > max_len and last > first:
        last -= 1
    a, b = segs[first][0], segs[last][1]
    if b - a > max_len:  # one very long segment: cut inside it
        b = a + max_len
    return (a, b) if b - a >= min(min_len, 5) else None


def pick_clips(segments, client, model=None, count=3, min_len=20, max_len=60, chunk_chars=None,
               mapping=None, log=print):
    model = model or analysis.default_model()
    text = timed_transcript(segments, mapping)
    if not text:
        raise ValueError("The transcript is empty.")
    chunks = analysis.chunk_text(text, chunk_chars or analysis.default_chunk_chars())
    prompt = CLIPS_PROMPT.format(count=count, min_len=min_len, max_len=max_len)
    candidates = []
    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            log(f"Clips: reading part {i}/{len(chunks)}...")
        candidates += _json(analysis.chat(client, model, prompt, chunk), "clips")

    chosen = []
    for c in sorted(candidates, key=lambda c: -_score(c)):
        start, end = parse_ts(c.get("start")), parse_ts(c.get("end"))
        if start is None or end is None:
            continue
        bounds = snap_clip(start, end, segments, min_len, max_len)
        if not bounds or any(bounds[0] < o["end"] and o["start"] < bounds[1] for o in chosen):
            continue
        chosen.append({"start": bounds[0], "end": bounds[1],
                       "title": str(c.get("title") or "").strip()[:80] or f"Clip {len(chosen) + 1}",
                       "reason": str(c.get("reason") or "").strip()[:300], "score": _score(c)})
        if len(chosen) == count:
            break
    return sorted(chosen, key=lambda c: c["start"])


def _score(c):
    try:
        return float(c.get("score") or 0)
    except (TypeError, ValueError):
        return 0.0


def slug(text):
    text = re.sub(r"[^\w\s-]", "", text.lower(), flags=re.UNICODE)
    return re.sub(r"[\s_-]+", "-", text).strip("-")[:40] or "clip"


def cut_clip(video_path, clip, cues, style, out_path, size, vertical=False, karaoke=False, labels=False):
    """Cut [start, end] from the video with burned-in subtitles; crop to 9:16 if vertical."""
    ass_path = os.path.splitext(out_path)[0] + ".ass"
    out_size = (1080, 1920) if vertical else size
    inside = [c for c in cues if c["end"] > clip["start"] and c["start"] < clip["end"]]
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(subtitles.to_ass(inside, style, out_size, karaoke=karaoke, labels=labels, offset=clip["start"]))
    filters = []
    if vertical:
        width, height = size
        if width * 16 > height * 9:  # wider than 9:16: keep the centre
            filters.append("crop=trunc(ih*9/16/2)*2:ih")
        filters.append("scale=1080:1920:force_original_aspect_ratio=decrease,pad=1080:1920:(ow-iw)/2:(oh-ih)/2")
    filters.append("subtitles=" + subtitles.ffmpeg_filter_path(ass_path))
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{clip['start']:.3f}", "-i", video_path, "-t", f"{clip['end'] - clip['start']:.3f}",
         "-vf", ",".join(filters), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out_path],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(ass_path)
    return out_path
