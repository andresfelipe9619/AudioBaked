"""Readable subtitles from WhisperX segments: .srt, .vtt and karaoke .ass.

Whisper segments can be long (a whole sentence or more), which makes poor
subtitles. With the word timings from alignment, each segment is cut into
cues of at most `max_lines` lines of `max_chars` characters, never longer
than `max_duration` seconds, and broken at pauses. Each cue starts with its
speaker label ("SPEAKER_00: ...", renamed later by speakers.py).

The karaoke .ass file highlights each word as it is spoken (word-level \\kf
tags). It has no speaker labels, which suits reels; burn it with --karaoke.
"""
import json
import os

DEFAULT_MAX_CHARS = 42      # common broadcast/Netflix line length
DEFAULT_MAX_LINES = 2
MAX_DURATION = 7.0          # seconds on screen, at most
PAUSE = 0.8                 # a silence this long starts a new cue


def format_srt_time(seconds):
    ms = max(0, round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def format_vtt_time(seconds):
    return format_srt_time(seconds).replace(",", ".")


def format_ass_time(seconds):
    cs = max(0, round(seconds * 100))
    h, cs = divmod(cs, 360_000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02}:{s:02}.{cs:02}"


def _timed_words(segment):
    """The segment's words, each with start/end. Words alignment couldn't time
    (numbers, symbols) get times interpolated from their neighbours."""
    start, end = float(segment["start"]), float(segment["end"])
    words = [w for w in segment.get("words") or [] if str(w.get("word", "")).strip()]
    if not words:
        return []
    out = [{"word": str(w["word"]).strip(), "start": w.get("start"), "end": w.get("end")} for w in words]
    for i, w in enumerate(out):
        if w["start"] is None:
            prev_end = out[i - 1]["end"] if i else start
            w["start"] = prev_end if prev_end is not None else start
    for i, w in enumerate(out):
        if w["end"] is None:
            nxt = next((x["start"] for x in out[i + 1:] if x["start"] is not None), end)
            w["end"] = max(w["start"], nxt)
    return out


def wrap(text, max_chars, max_lines=None):
    """Split text into lines of at most max_chars, balanced when there are two."""
    words = text.split()
    if not words:
        return []
    lines, current = [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > max_chars:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    lines.append(current)
    if len(lines) == 2:  # balance "a long first line / two" into similar halves
        best = lines
        for cut in range(1, len(words)):
            a, b = " ".join(words[:cut]), " ".join(words[cut:])
            if len(a) <= max_chars and len(b) <= max_chars and abs(len(a) - len(b)) < abs(len(best[0]) - len(best[1])):
                best = [a, b]
        lines = best
    return lines


def build_cues(segments, max_chars=DEFAULT_MAX_CHARS, max_lines=DEFAULT_MAX_LINES,
               max_duration=MAX_DURATION, pause=PAUSE):
    """Returns cues: {start, end, speaker, lines, words}."""
    limit = max_chars * max_lines
    cues = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        speaker = segment.get("speaker") or "SPEAKER_UNKNOWN"
        words = _timed_words(segment)
        if not words:  # no word timings: one cue for the whole segment
            cues.append({"start": float(segment["start"]), "end": float(segment["end"]),
                         "speaker": speaker, "lines": wrap(text, max_chars), "words": []})
            continue
        group = []
        for word in words:
            if group:
                candidate = " ".join(w["word"] for w in group + [word])
                if (len(candidate) > limit or len(wrap(candidate, max_chars)) > max_lines
                        or word["end"] - group[0]["start"] > max_duration
                        or word["start"] - group[-1]["end"] >= pause):
                    cues.append(_cue(group, speaker, max_chars))
                    group = []
            group.append(word)
        if group:
            cues.append(_cue(group, speaker, max_chars))
    return cues


def _cue(words, speaker, max_chars):
    text = " ".join(w["word"] for w in words)
    return {"start": words[0]["start"], "end": max(words[-1]["end"], words[0]["start"] + 0.3),
            "speaker": speaker, "lines": wrap(text, max_chars), "words": words}


def _labelled(cue, speakers):
    lines = list(cue["lines"])
    if speakers and lines:
        lines[0] = f"{cue['speaker']}: {lines[0]}"
    return lines


def to_srt(cues, speakers=True):
    blocks = []
    for i, cue in enumerate(cues, 1):
        body = "\n".join(_labelled(cue, speakers))
        blocks.append(f"{i}\n{format_srt_time(cue['start'])} --> {format_srt_time(cue['end'])}\n{body}\n")
    return "\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(cues, speakers=True):
    blocks = ["WEBVTT\n"]
    for cue in cues:
        body = "\n".join(_labelled(cue, speakers)).replace("-->", "->")
        blocks.append(f"{format_vtt_time(cue['start'])} --> {format_vtt_time(cue['end'])}\n{body}\n")
    return "\n".join(blocks)


ASS_HEADER = """[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,64,&H0000E5FF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,4,1,2,80,80,70,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ass_text(text):
    # ASS has no escape for these: { } start override tags, \ starts \N etc.
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def to_ass(cues):
    """Karaoke subtitles: each word turns yellow as it is spoken (no speaker labels)."""
    events = []
    for cue in cues:
        if cue["words"]:
            parts, at = [], cue["start"]
            line_breaks = set()
            count = 0
            for line in cue["lines"][:-1]:
                count += len(line.split())
                line_breaks.add(count)
            for i, word in enumerate(cue["words"]):
                if word["start"] > at:  # silence before the word: nothing highlighted
                    parts.append(f"{{\\k{round((word['start'] - at) * 100)}}}")
                    at = word["start"]
                nxt = cue["words"][i + 1]["start"] if i + 1 < len(cue["words"]) else cue["end"]
                dur = max(1, round((max(nxt, word["end"]) - at) * 100))
                sep = "\\N" if i + 1 in line_breaks else " "
                parts.append(f"{{\\kf{dur}}}{_ass_text(word['word'])}{sep}")
                at = max(nxt, word["end"])
            text = "".join(parts).rstrip()
        else:
            text = "\\N".join(_ass_text(line) for line in cue["lines"])
        events.append(f"Dialogue: 0,{format_ass_time(cue['start'])},{format_ass_time(cue['end'])},"
                      f"Default,,0,0,0,,{text}")
    return ASS_HEADER + "\n".join(events) + "\n"


def save_segments(segments, path):
    """Keep the timed segments, so subtitles can be re-cut later without re-transcribing."""
    keep = [{"start": s["start"], "end": s["end"], "text": s.get("text", ""),
             "speaker": s.get("speaker"), "words": s.get("words") or []} for s in segments]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(keep, f, ensure_ascii=False)
    return path


def load_segments(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_all(cues, base_path, karaoke=False):
    """Write <base>.srt and <base>.vtt (and <base>.ass with karaoke). Returns the paths."""
    paths = {"srt": base_path + ".srt", "vtt": base_path + ".vtt"}
    with open(paths["srt"], "w", encoding="utf-8") as f:
        f.write(to_srt(cues))
    with open(paths["vtt"], "w", encoding="utf-8") as f:
        f.write(to_vtt(cues))
    if karaoke:
        paths["ass"] = base_path + ".ass"
        with open(paths["ass"], "w", encoding="utf-8") as f:
            f.write(to_ass(cues))
    return paths


def ffmpeg_filter_path(path):
    """Escape a file path for ffmpeg's subtitles= filter (option level, then graph level)."""
    path = os.path.abspath(path).replace("\\", "/")  # forward slashes work on Windows too
    for ch in "\\:'":
        path = path.replace(ch, "\\" + ch)
    for ch in "\\'[],;":
        path = path.replace(ch, "\\" + ch)
    return path
