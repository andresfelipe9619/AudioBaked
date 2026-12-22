"""Transcript editor backend: fix text and speakers, then rewrite .txt/.srt/.vtt.

Works on a recording's folder (<output-dir>/<name>/) through its
<name>_segments.json, which keeps the raw labels (SPEAKER_00) and timings.
Names live in speakers.json, as with speakers.py. Saving:

* updates the segments (an edited line loses its word timings, so its
  subtitle timing is spread over the line; empty lines are removed),
* rewrites <name>.txt, .srt and .vtt (and the karaoke .ass if there is one)
  with the names applied, keeping the line length the first run used,
* leaves analysis, translations, chapters and burned videos alone: delete
  one and run main.py again to remake it from the edited transcript.
"""
import json
import os
import re

from audiobaked import speakers as speakers_lib
from audiobaked import subtitles as subtitles_lib

LISTEN_SUFFIXES = ("_listen.m4a", ".mp3", "_clean.wav")  # playable copies, best first
SPEAKER_RE = re.compile(r"^SPEAKER_(\d{2,3}|UNKNOWN)$")
MAX_TEXT = 2000


def recording_dir(output_dir, name):
    """The folder of recording `name` in output_dir, or None. Only plain names, no paths."""
    if not name or name.startswith(".") or os.path.basename(name) != name or name in ("..",):
        return None
    path = os.path.join(output_dir, name)
    return path if os.path.isfile(os.path.join(path, f"{name}_segments.json")) else None


def list_recordings(output_dir):
    if not os.path.isdir(output_dir):
        return []
    return [n for n in sorted(os.listdir(output_dir)) if recording_dir(output_dir, n)]


def audio_file(directory):
    name = os.path.basename(directory)
    for suffix in LISTEN_SUFFIXES:
        if os.path.isfile(os.path.join(directory, name + suffix)):
            return name + suffix
    return None


def _paths(directory):
    base = os.path.join(directory, os.path.basename(directory))
    return {k: base + ext for k, ext in (("segments", "_segments.json"), ("txt", ".txt"), ("srt", ".srt"),
                                         ("vtt", ".vtt"), ("ass", ".ass"))}


def _names(directory):
    path = os.path.join(directory, "speakers.json")
    try:
        return speakers_lib.load_names_file(path) if os.path.isfile(path) else {}
    except ValueError:
        return {}


def load(directory):
    paths = _paths(directory)
    segments = subtitles_lib.load_segments(paths["segments"])
    labels = []
    for s in segments:
        label = s.get("speaker") or "SPEAKER_UNKNOWN"
        if label not in labels:
            labels.append(label)
    return {
        "name": os.path.basename(directory),
        "segments": [{"start": s["start"], "end": s["end"], "speaker": s.get("speaker") or "SPEAKER_UNKNOWN",
                      "text": str(s.get("text", "")).strip()} for s in segments],
        "labels": labels,
        "names": _names(directory),
        "audio": audio_file(directory),
        "karaoke": os.path.isfile(paths["ass"]),
    }


def layout(srt_path):
    """(max_chars, max_lines) the existing .srt was cut with, so a re-cut looks the same."""
    try:
        with open(srt_path, encoding="utf-8") as f:
            blocks = f.read().strip().split("\n\n")
    except OSError:
        return subtitles_lib.DEFAULT_MAX_CHARS, subtitles_lib.DEFAULT_MAX_LINES
    longest, most = 0, 0
    for block in blocks:
        lines = block.split("\n")[2:]
        if lines:
            lines[0] = re.sub(r"^[^:]{1,40}:\s", "", lines[0])  # leave the speaker label out
            longest = max(longest, *(len(line) for line in lines))
            most = max(most, len(lines))
    if not longest:
        return subtitles_lib.DEFAULT_MAX_CHARS, subtitles_lib.DEFAULT_MAX_LINES
    return min(max(longest, 16), 60), min(max(most, 1), 3)


def clean_names(names):
    out = {}
    for label, name in (names or {}).items():
        name = speakers_lib.clean_name(str(name or ""))[:60]
        if SPEAKER_RE.match(str(label)) and name and name != label:
            out[str(label)] = name
    return out


def save(directory, edits, names):
    """edits: [{"text", "speaker"}], one per segment, in order (from load()).
    names: {label: name}; a missing or empty name removes it. Returns the files written."""
    paths = _paths(directory)
    segments = subtitles_lib.load_segments(paths["segments"])
    if not isinstance(edits, list) or len(edits) != len(segments):
        raise ValueError("The transcript changed on disk since the editor loaded it. Reload the page.")
    kept = []
    for seg, edit in zip(segments, edits):
        text = " ".join(str((edit or {}).get("text", "")).split())[:MAX_TEXT]
        if not text:
            continue  # line deleted
        speaker = str((edit or {}).get("speaker") or seg.get("speaker") or "SPEAKER_UNKNOWN")
        if not SPEAKER_RE.match(speaker):
            raise ValueError(f"Not a speaker label: {speaker!r}")
        if text != " ".join(str(seg.get("text", "")).split()):
            seg["text"], seg["words"] = text, []  # word timings no longer match
        if speaker != seg.get("speaker"):
            seg["speaker"] = speaker
            for word in seg.get("words") or []:
                word["speaker"] = speaker
        kept.append(seg)
    if not kept:
        raise ValueError("Nothing left to save: every line is empty.")

    mapping = clean_names(names)
    max_chars, max_lines = layout(paths["srt"])
    subtitles_lib.save_segments(kept, paths["segments"])
    with open(paths["txt"], "w", encoding="utf-8") as f:
        f.write("".join(f"{mapping.get(s['speaker'], s['speaker'])}: {s['text'].strip()}\n" for s in kept))
    cues = subtitles_lib.rename_speakers(subtitles_lib.build_cues(kept, max_chars, max_lines), mapping)
    written = subtitles_lib.write_all(cues, paths["txt"][:-4], karaoke=os.path.isfile(paths["ass"]))

    names_path = os.path.join(directory, "speakers.json")
    if mapping or os.path.isfile(names_path):
        with open(names_path, "w", encoding="utf-8") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
    return [os.path.basename(p) for p in [paths["segments"], paths["txt"], *written.values()]]
