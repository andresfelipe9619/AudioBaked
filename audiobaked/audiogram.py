"""Audiograms: a captioned waveform video, for sharing audio where there is no video.

    python main.py episode.mp3 --audiogram best              # the AI picks the best moments
    python main.py episode.mp3 --audiogram 12:30-13:15       # a moment you choose (or several, comma-separated)
    python main.py voice_note.m4a --audiogram all --audiogram-shape vertical

Each audiogram is one ffmpeg pass: a background (a colour or --audiogram-image),
the moving waveform, the title at the top, the subtitles (word by word with
--karaoke) and a thin progress bar. Files go to <name>_audiograms/, with
<name>_audiograms.json listing each one's time and title.
"""
import os
import re
import subprocess

from audiobaked import reels
from audiobaked import subtitles

SHAPES = {"square": (1080, 1080), "vertical": (1080, 1920), "wide": (1920, 1080)}
# Per shape: subtitle margin from the bottom, waveform centre and height (fractions of the height),
# and characters per subtitle line.
LAYOUT = {
    "square": {"margin": 0.13, "wave_y": 0.45, "wave_h": 0.24, "max_chars": 20},
    "vertical": {"margin": 0.24, "wave_y": 0.45, "wave_h": 0.16, "max_chars": 16},
    "wide": {"margin": 0.10, "wave_y": 0.43, "wave_h": 0.28, "max_chars": 32},
}
DEFAULT_BACKGROUND = "#1F1D1A"
MAX_SECONDS = 600  # longer audiograms are rarely what anyone wants; "all" warns past this
FPS = 30


def parse_spec(value):
    """'best', 'all', or '1:20-2:05[,3:00-3:40]' -> 'best' | 'all' | [(start, end), ...]. Raises ValueError."""
    text = str(value or "").strip().lower()
    if text in ("best", "all"):
        return text
    ranges = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        match = re.fullmatch(r"([\d:.]+)\s*-\s*([\d:.]+)", part)
        start, end = (reels.parse_ts(match.group(1)), reels.parse_ts(match.group(2))) if match else (None, None)
        if start is None or end is None:
            raise ValueError(f"--audiogram: use best, all, or START-END like 1:20-2:05 (not {part!r})")
        if end <= start:
            raise ValueError(f"--audiogram: {part} ends before it starts")
        if end - start > MAX_SECONDS:
            raise ValueError(f"--audiogram: {part} is longer than {MAX_SECONDS // 60} minutes")
        ranges.append((start, end))
    if not ranges:
        raise ValueError("--audiogram: use best, all, or START-END like 1:20-2:05")
    return ranges


def hex_color(value):
    """'#RRGGBB' -> '0xRRGGBB' for ffmpeg. Raises ValueError."""
    subtitles.ass_color(value)  # validates
    return "0x" + str(value).strip().lstrip("#").upper()


def style_for(style, shape, max_chars=None):
    """The subtitle style adjusted to the shape: margin and line length."""
    layout = LAYOUT[shape]
    return dict(style, margin=layout["margin"], max_chars=max_chars or min(style["max_chars"], layout["max_chars"]),
                position="bottom")


def title_event(title, size, duration):
    """An ASS line with the title at the top, for the whole audiogram."""
    width, height = size
    px = round(0.055 * min(width, height))
    text = subtitles._ass_text(title)
    return (f"Dialogue: 1,{subtitles.format_ass_time(0)},{subtitles.format_ass_time(duration)},Default,,0,0,0,,"
            f"{{\\an8\\pos({width // 2},{round(height * 0.08)})\\fs{px}\\b1\\bord0\\shad0}}{text}\n")


def filter_graph(size, duration, wave_color, layout, image=False):
    """The -filter_complex for: inputs 0 = audio, 1 = background (image or colour), 2 = progress bar colour."""
    width, height = size
    wave_w, wave_h = round(width * 0.84) // 2 * 2, round(height * layout["wave_h"]) // 2 * 2
    wave_top = round(height * layout["wave_y"] - wave_h / 2)
    background = (f"[1:v]scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height},"
                  f"setsar=1,colorchannelmixer=rr=0.45:gg=0.45:bb=0.45,fps={FPS}[bg]" if image
                  else f"[1:v]setsar=1[bg]")
    return ";".join([
        background,
        f"[0:a]showwaves=s={wave_w}x{wave_h}:mode=cline:rate={FPS}:scale=sqrt:draw=full:colors={wave_color},format=rgba[wave]",
        f"[bg][wave]overlay=(W-w)/2:{wave_top}:shortest=1[v1]",
        # A bar along the bottom that fills up as the audiogram plays.
        f"[v1][2:v]overlay=x='-w+w*t/{duration:.3f}':y=H-h:shortest=1[v2]",
        "[v2]subtitles={ass}[v]",
    ])


def render(audio_path, start, end, cues, style, out_path, shape="square", title=None, image=None,
           background=DEFAULT_BACKGROUND, karaoke=False, labels=False):
    """One audiogram of audio_path[start:end]. cues: subtitle cues of the whole recording."""
    size = SHAPES[shape]
    width, height = size
    duration = end - start
    ass_path = os.path.splitext(out_path)[0] + ".ass"
    inside = [c for c in cues if c["end"] > start and c["start"] < end]
    ass = subtitles.to_ass(inside, style, size, karaoke=karaoke, labels=labels, offset=start)
    if title:
        ass += title_event(title, size, duration)
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(ass)
    wave_color = hex_color(style["highlight"])
    graph = filter_graph(size, duration, wave_color, LAYOUT[shape], image=bool(image)).replace(
        "{ass}", subtitles.ffmpeg_filter_path(ass_path))
    bar_h = max(4, round(height * 0.008))
    inputs = ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", audio_path]
    inputs += (["-loop", "1", "-i", image] if image
               else ["-f", "lavfi", "-i", f"color=c={hex_color(background)}:s={width}x{height}:r={FPS}"])
    inputs += ["-f", "lavfi", "-i", f"color=c={wave_color}:s={width}x{bar_h}:r={FPS}"]
    try:
        subprocess.run(
            ["ffmpeg", "-y", *inputs, "-filter_complex", graph, "-map", "[v]", "-map", "0:a",
             "-t", f"{duration:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
             "-r", str(FPS), "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", out_path],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-3:]
        raise RuntimeError("ffmpeg could not make the audiogram: " + " / ".join(tail)) from None
    finally:
        if os.path.exists(ass_path):
            os.remove(ass_path)
    return out_path


def moments(spec, segments, total, pick=None, saved_clips=None):
    """The (start, end, title) list for a spec. pick(): the AI's clips (for 'best');
    saved_clips: an earlier <name>_clips.json's clips, reused for 'best' without asking the AI again."""
    if spec == "all":
        return [{"start": 0.0, "end": total, "title": None}]
    if spec == "best":
        clips = saved_clips if saved_clips else (pick() if pick else [])
        return [{"start": float(c["start"]), "end": float(c["end"]), "title": c.get("title")} for c in clips]
    out = []
    for start, end in spec:
        if start >= total:
            raise ValueError(f"--audiogram: {reels.fmt_ts(start)} is past the end ({reels.fmt_ts(total)})")
        out.append({"start": start, "end": min(end, total), "title": None})
    return out
