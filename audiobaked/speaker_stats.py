"""Who talked how much: talk time, turns and longest monologue per speaker.

Computed from a recording's <name>_segments.json (the timed lines with their
speaker labels), with names from speakers.json applied. Used by main.py
(writes <name>_speakers.csv and gives the analysis a summary) and by the
transcript editor (shows it, and rewrites the CSV on save).

A turn is a run of consecutive lines by the same speaker; its length runs
from its first line's start to its last line's end, so short pauses inside
it count. Talk time only counts the lines themselves.
"""
import csv
import os

UNKNOWN = "SPEAKER_UNKNOWN"
FIELDS = ("speaker", "label", "talk_seconds", "share_percent", "turns", "longest_turn_seconds",
          "longest_turn_start", "words", "words_per_minute")


def _duration(seg):
    try:
        return max(0.0, float(seg["end"]) - float(seg["start"]))
    except (KeyError, TypeError, ValueError):
        return 0.0


def compute(segments, names=None):
    """Stats per speaker, most talk time first. [] when nobody is labelled (no diarization)."""
    names = names or {}
    lines = [s for s in segments if str(s.get("text", "")).strip()]
    if not any((s.get("speaker") or UNKNOWN) != UNKNOWN for s in lines):
        return []
    stats, turn = {}, None  # turn: [label, start, end]

    def close(t):
        if t:
            entry = stats[t[0]]
            length = max(0.0, t[2] - t[1])
            if length > entry["longest_turn_seconds"]:
                entry["longest_turn_seconds"], entry["longest_turn_start"] = length, t[1]

    for seg in lines:
        label = seg.get("speaker") or UNKNOWN
        entry = stats.setdefault(label, {"label": label, "speaker": names.get(label) or label, "talk_seconds": 0.0,
                                         "turns": 0, "longest_turn_seconds": 0.0, "longest_turn_start": 0.0,
                                         "words": 0})
        entry["talk_seconds"] += _duration(seg)
        entry["words"] += len(str(seg.get("text", "")).split())
        start, end = float(seg.get("start") or 0), float(seg.get("end") or 0)
        if turn and turn[0] == label:
            turn[2] = max(turn[2], end)
        else:
            close(turn)
            entry["turns"] += 1
            turn = [label, start, end]
    close(turn)

    total = sum(e["talk_seconds"] for e in stats.values()) or 1.0
    out = []
    for e in stats.values():
        minutes = e["talk_seconds"] / 60
        out.append(dict(e, talk_seconds=round(e["talk_seconds"], 1),
                        share_percent=round(100 * e["talk_seconds"] / total, 1),
                        longest_turn_seconds=round(e["longest_turn_seconds"], 1),
                        longest_turn_start=round(e["longest_turn_start"], 1),
                        words_per_minute=round(e["words"] / minutes) if minutes >= 0.1 else None))
    out.sort(key=lambda e: -e["talk_seconds"])
    return out


def fmt_duration(seconds):
    seconds = int(round(seconds))
    h, m, s = seconds // 3600, seconds // 60 % 60, seconds % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def summary(stats):
    """A few lines for the analysis prompt and the console."""
    return "\n".join(
        f"- {e['speaker']}: {e['share_percent']:g}% of talk time ({fmt_duration(e['talk_seconds'])}), "
        f"{e['turns']} turn{'s' if e['turns'] != 1 else ''}, longest {fmt_duration(e['longest_turn_seconds'])} "
        f"at {fmt_duration(e['longest_turn_start'])}"
        for e in stats)


def write_csv(stats, path):
    """UTF-8 with a BOM, so Excel shows accents (like <name>_actions.csv)."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({k: ("" if e.get(k) is None else e.get(k)) for k in FIELDS} for e in stats)
    os.replace(tmp, path)
    return path
