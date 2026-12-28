"""Transcript editor backend: fix text and speakers, then rewrite .txt/.srt/.vtt.

Works on a recording's folder (<output-dir>/<name>/) through its
<name>_segments.json, which keeps the raw labels (SPEAKER_00) and timings.
Names live in speakers.json, as with speakers.py. Saving:

* updates the segments. An edited line loses its word timings, so its
  subtitle timing is spread over the line; empty lines are removed. Lines can
  be split and merged: a split is cut at its word timings while the number of
  words is the same (a piece whose words are unchanged keeps them), and
  otherwise each piece gets a share of the line's time by length,
* rewrites <name>.txt, .srt and .vtt (and the karaoke .ass if there is one)
  with the names applied, keeping the line length the first run used,
* rewrites <name>_speakers.csv (talk time per speaker) when there are speakers,
* leaves analysis, translations, chapters and burned videos alone: delete
  one and run main.py again to remake it from the edited transcript.
"""
import json
import os
import re

from audiobaked import speaker_stats as stats_lib
from audiobaked import speakers as speakers_lib
from audiobaked import subtitles as subtitles_lib

LISTEN_SUFFIXES = ("_listen.m4a", ".mp3", "_clean.wav")  # playable copies, best first
SPEAKER_RE = re.compile(r"^SPEAKER_(\d{2,3}|UNKNOWN)$")
MAX_TEXT = 2000
DOUBT_SCORE = 0.5  # words WhisperX aligned with a lower score are flagged in the editor


def doubt_score():
    try:
        return min(max(float(os.getenv("AUDIOBAKED_DOUBT_SCORE", DOUBT_SCORE)), 0.0), 1.0)
    except ValueError:
        return DOUBT_SCORE


def word_scores(seg):
    """[[start, score], ...] for each word of the line's text, or None when the saved words don't
    line up with the text (edited lines, transcripts without alignment). The score is WhisperX's
    alignment score (mlx-whisper's probability), 0-1; None for a word without one."""
    words, tokens = seg.get("words") or [], _tokens(seg.get("text"))
    if not words or len(words) != len(tokens):
        return None
    out = []
    for w in words:
        score = w.get("score", w.get("probability"))
        out.append([w.get("start"), round(float(score), 3) if isinstance(score, (int, float)) else None])
    return out if any(score is not None for _, score in out) else None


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
                                         ("vtt", ".vtt"), ("ass", ".ass"), ("stats", "_speakers.csv"))}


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
                      "text": str(s.get("text", "")).strip(), "words": word_scores(s)} for s in segments],
        "doubt_score": doubt_score(),
        "stats": stats_lib.compute(segments, _names(directory)),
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


STALE = "The transcript changed on disk since the editor loaded it. Reload the page."


def _groups(edits, count):
    """Group the edits by the original segments they came from ("src": a run of indices, as
    load() numbered them; without it, edit i is segment i). Consecutive edits with the same
    src are the pieces of a split line; a src of several indices is a merged line. The groups
    must cover every segment once, in order."""
    if not isinstance(edits, list):
        raise ValueError(STALE)
    groups, expected = [], 0
    for i, edit in enumerate(edits):
        if not isinstance(edit, dict):
            raise ValueError(STALE)
        src = edit.get("src", [i] if len(edits) == count else None)
        if not (isinstance(src, list) and src and all(isinstance(n, int) for n in src)
                and src == list(range(src[0], src[0] + len(src)))):
            raise ValueError(STALE)
        if groups and groups[-1][0] == src:
            groups[-1][1].append(edit)  # another piece of a split line
            continue
        if src[0] != expected:
            raise ValueError(STALE)
        groups.append((src, [edit]))
        expected = src[-1] + 1
    if expected != count:
        raise ValueError(STALE)
    return groups


def _tokens(text):
    return " ".join(str(text or "").split()).split(" ") if str(text or "").strip() else []


def _pieces(segs, texts):
    """Timings and words for the new lines `texts` made from the original segments `segs`."""
    start, end = segs[0]["start"], segs[-1]["end"]
    words = [w for s in segs for w in (s.get("words") or [])]
    original = [t for s in segs for t in _tokens(s.get("text"))]
    timed = len(words) == len(original) and all("start" in w and "end" in w for w in words)
    pieces, used = [], 0
    if timed and sum(len(_tokens(text)) for text in texts) == len(original):
        # Same number of words (fixed spellings, a split): cut at word boundaries. A piece keeps
        # its words' timings only if its words are unchanged.
        for k, text in enumerate(texts):
            n = len(_tokens(text))
            own, was = words[used:used + n], original[used:used + n]
            used += n
            first, last = k == 0, k == len(texts) - 1  # the outer edges stay where they were
            if own:
                pieces.append((start if first else own[0]["start"], end if last else own[-1]["end"],
                               own if _tokens(text) == was else []))
            else:
                pieces.append((start, start, []))
        return pieces
    total = sum(len(t) for t in texts) or 1
    at = start
    for k, text in enumerate(texts):  # words changed: share the time by length
        share = end if k == len(texts) - 1 else at + (end - start) * len(text) / total
        same = len(texts) == 1 and len(segs) == 1 and text == " ".join(_tokens(segs[0].get("text")))
        pieces.append((at, share, list(words) if same else []))
        at = share
    return pieces


def save(directory, edits, names):
    """edits: [{"text", "speaker", "src"}] in order, from load()'s segments, with lines split
    (pieces share a src) or merged (src lists several). names: {label: name}; a missing or empty
    name removes it. Returns the files written."""
    paths = _paths(directory)
    segments = subtitles_lib.load_segments(paths["segments"])
    kept = []
    for src, group in _groups(edits, len(segments)):
        segs = [segments[n] for n in src]
        texts = [" ".join(str(e.get("text", "")).split())[:MAX_TEXT] for e in group]
        for edit, text, (start, end, words) in zip(group, texts, _pieces(segs, texts)):
            if not text:
                continue  # line deleted
            speaker = str(edit.get("speaker") or segs[0].get("speaker") or "SPEAKER_UNKNOWN")
            if not SPEAKER_RE.match(speaker):
                raise ValueError(f"Not a speaker label: {speaker!r}")
            seg = {k: v for k, v in segs[0].items() if k not in ("start", "end", "text", "words", "speaker")}
            seg.update(start=start, end=end, text=text, speaker=speaker,
                       words=[dict(w, speaker=speaker) if "speaker" in w else w for w in words])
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
    files = [paths["segments"], paths["txt"], *written.values()]
    stats = stats_lib.compute(kept, mapping)
    if stats:
        files.append(stats_lib.write_csv(stats, paths["stats"]))
    return [os.path.basename(p) for p in files]


def add_fix(fixes_path, find, replace, note):
    """Remember a find & replace in transcript_fixes.json (see clean_transcripts.py) as a
    whole-word, case-insensitive pattern. Returns False if it was already there."""
    find, replace = " ".join(str(find).split())[:200], " ".join(str(replace).split())[:200]
    if not find:
        raise ValueError("Nothing to find.")
    pattern = (r"\b" if re.match(r"\w", find) else "") + re.escape(find) + (r"\b" if re.search(r"\w$", find) else "")
    try:
        with open(fixes_path, encoding="utf-8") as f:
            fixes = json.load(f)
    except FileNotFoundError:
        fixes = []
    except ValueError:
        raise ValueError(f"{os.path.basename(fixes_path)} is not valid JSON; fix it by hand first.")
    if not isinstance(fixes, list):
        raise ValueError(f"{os.path.basename(fixes_path)} should be a list of fixes.")
    if any(isinstance(x, dict) and x.get("pattern") == pattern and x.get("replacement") == replace for x in fixes):
        return False
    fixes.append({"pattern": pattern, "replacement": replace, "why": note})
    tmp = fixes_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(fixes, f, ensure_ascii=False, indent=2)
        f.write("\n")
    os.replace(tmp, fixes_path)
    return True
