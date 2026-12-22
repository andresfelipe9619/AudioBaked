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
        estimated = not words
        if estimated:  # no word timings (e.g. translated text): spread the segment's time by length
            words = _estimated_words(text, float(segment["start"]), float(segment["end"]))
        # Estimated timings say nothing about pauses or pace: split those by length only.
        too_long, gap = (float("inf"), float("inf")) if estimated else (max_duration, pause)
        group, first = [], len(cues)
        for word in words:
            if group:
                candidate = " ".join(w["word"] for w in group + [word])
                if (len(candidate) > limit or len(wrap(candidate, max_chars)) > max_lines
                        or word["end"] - group[0]["start"] > too_long
                        or word["start"] - group[-1]["end"] >= gap):
                    cues.append(_cue(group, speaker, max_chars))
                    group = []
            group.append(word)
        if group:
            cues.append(_cue(group, speaker, max_chars))
        if estimated:  # don't pretend to know word timings (no karaoke on these)
            for cue in cues[first:]:
                cue["words"] = []
            cues[-1]["end"] = max(cues[-1]["end"], float(segment["end"]))
    return cues


def _estimated_words(text, start, end):
    tokens = text.split()
    total = sum(len(t) + 1 for t in tokens)
    span = max(end - start, 0.01)
    out, at = [], start
    for t in tokens:
        dur = span * (len(t) + 1) / total
        out.append({"word": t, "start": at, "end": at + dur})
        at += dur
    return out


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


# Burn-in styles. Sizes and margins are fractions of the video height (or width
# for side margins), so a style looks the same at 720p, 4K or 1080x1920.
STYLES = {
    "default": {"font": "Arial", "size": 0.055, "color": "#FFFFFF", "highlight": "#FFE500",
                "outline": 0.004, "bold": True, "box": False, "position": "bottom", "margin": 0.065,
                "labels": True, "max_chars": DEFAULT_MAX_CHARS, "uppercase": False},
    "vertical": {"font": "Arial", "size": 0.046, "color": "#FFFFFF", "highlight": "#FFE500",
                 "outline": 0.0035, "bold": True, "box": False, "position": "bottom", "margin": 0.22,
                 "labels": False, "max_chars": 16, "uppercase": True},
    "boxed": {"font": "Arial", "size": 0.05, "color": "#FFFFFF", "highlight": "#FFE500",
              "outline": 0.008, "bold": False, "box": True, "position": "bottom", "margin": 0.06,
              "labels": True, "max_chars": DEFAULT_MAX_CHARS, "uppercase": False},
    "minimal": {"font": "Arial", "size": 0.045, "color": "#FFFFFF", "highlight": "#7CD9FF",
                "outline": 0.002, "bold": False, "box": False, "position": "bottom", "margin": 0.05,
                "labels": False, "max_chars": DEFAULT_MAX_CHARS, "uppercase": False},
}
POSITIONS = {"bottom": 2, "middle": 5, "top": 8}


def ass_color(value, alpha=0):
    """'#RRGGBB' (or 'RRGGBB') -> ASS '&HAABBGGRR'."""
    value = str(value).strip().lstrip("#")
    if len(value) != 6 or any(c not in "0123456789abcdefABCDEF" for c in value):
        raise ValueError(f"Not a colour: {value!r} (use #RRGGBB, e.g. #FFE500)")
    r, g, b = value[0:2], value[2:4], value[4:6]
    return f"&H{alpha:02X}{b}{g}{r}".upper()


def resolve_style(name="default", **overrides):
    """A style preset with non-None overrides applied (font, size, color, highlight, position, ...)."""
    if name not in STYLES:
        raise ValueError(f"Unknown subtitle style {name!r}. Choose from: {', '.join(STYLES)}")
    style = dict(STYLES[name])
    style.update({k: v for k, v in overrides.items() if v is not None})
    if style["position"] not in POSITIONS:
        raise ValueError(f"Unknown position {style['position']!r}. Choose from: {', '.join(POSITIONS)}")
    ass_color(style["color"])
    ass_color(style["highlight"])
    return style


def ass_header(style=None, size=(1920, 1080)):
    style = style or STYLES["default"]
    width, height = size
    font_px = max(8, round(style["size"] * height))
    outline = max(1, round(style["outline"] * height))
    side = round(0.05 * width)
    primary = ass_color(style["color"])
    karaoke_fill = ass_color(style["highlight"])
    if style["box"]:  # BorderStyle 3: an opaque box behind the text, coloured by OutlineColour
        border, outline_colour, back = 3, "&H60000000", "&H60000000"
    else:
        border, outline_colour, back = 1, "&H00000000", "&H64000000"
    # Karaoke: SecondaryColour before a word is spoken, PrimaryColour after.
    return f"""[Script Info]
ScriptType: v4.00+
WrapStyle: 0
ScaledBorderAndShadow: yes
PlayResX: {width}
PlayResY: {height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{style["font"]},{font_px},{primary},{primary},{outline_colour},{back},{-1 if style["bold"] else 0},0,0,0,100,100,0,0,{border},{outline},1,{POSITIONS[style["position"]]},{side},{side},{round(style["margin"] * height)},1
Style: Karaoke,{style["font"]},{font_px},{karaoke_fill},{primary},{outline_colour},{back},{-1 if style["bold"] else 0},0,0,0,100,100,0,0,{border},{outline},1,{POSITIONS[style["position"]]},{side},{side},{round(style["margin"] * height)},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


ASS_HEADER = ass_header()


def _ass_text(text):
    # ASS has no escape for these: { } start override tags, \ starts \N etc.
    return text.replace("\\", "/").replace("{", "(").replace("}", ")")


def to_ass(cues, style=None, size=(1920, 1080), karaoke=True, labels=False, offset=0.0):
    """ASS subtitles. karaoke: each word fills in as it is spoken. labels: start each cue
    with its speaker. offset: seconds subtracted from every time (for cut clips)."""
    style = style or STYLES["default"]
    upper = (lambda t: t.upper()) if style.get("uppercase") else (lambda t: t)
    events = []
    for cue in cues:
        start, end = cue["start"] - offset, cue["end"] - offset
        if end <= 0:
            continue
        prefix = _ass_text(f"{cue['speaker']}: ") if labels and cue.get("speaker") else ""
        if karaoke and cue["words"]:
            parts, at = [prefix] if prefix else [], cue["start"]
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
                parts.append(f"{{\\kf{dur}}}{_ass_text(upper(word['word']))}{sep}")
                at = max(nxt, word["end"])
            text, name = "".join(parts).rstrip(), "Karaoke"
        else:
            text, name = prefix + "\\N".join(_ass_text(upper(line)) for line in cue["lines"]), "Default"
        events.append(f"Dialogue: 0,{format_ass_time(max(0, start))},{format_ass_time(end)},"
                      f"{name},,0,0,0,,{text}")
    return ass_header(style, size) + "\n".join(events) + "\n"


def rename_speakers(cues, mapping):
    """Cues with SPEAKER_NN replaced by names from a speakers.json mapping."""
    if not mapping:
        return cues
    return [dict(c, speaker=mapping.get(c["speaker"], c["speaker"])) for c in cues]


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
