"""Give diarization labels real names: SPEAKER_00 -> Ana.

Names can be given in order of appearance ("Ana,Luis": the first voice heard is
Ana), as explicit pairs ("SPEAKER_01=Luis,SPEAKER_00=Ana"), as a JSON file
({"SPEAKER_00": "Ana"}), or guessed by the AI from the conversation (people
introducing themselves or addressing each other). Explicit names win over
guesses.

main.py applies names right after transcription. This module is also a command
for transcripts you already have (it rewrites them in place):

    python speakers.py output/call/call.txt --names "Ana,Luis"
    python speakers.py output/call/call.txt --guess
    python speakers.py output/call/call.txt --names-file speakers.json

Passing a .txt also renames its sibling .srt (and vice versa). The mapping used
is saved as speakers.json next to the transcript.
"""
import argparse
import json
import os
import re

from audiobaked import analysis
LABEL_RE = re.compile(r"^(SPEAKER_\d+)(?=:)", re.MULTILINE)
MAX_NAME_CHARS = 40
GUESS_SAMPLE_CHARS = 20_000

GUESS_PROMPT = """You identify speakers in a transcript. Speakers are labelled
SPEAKER_00, SPEAKER_01, and so on. Give a speaker's real name only when the
transcript makes it clear: they introduce themselves, someone greets or addresses
them by name, or they are clearly referred to by name. Do not guess from voice,
role or topic. Reply with only a JSON object mapping every label to a name
string, or to null when the name is not clear. Use first names unless the
transcript only gives a full name."""


def labels_in_order(text):
    """Unique SPEAKER_NN labels in order of first appearance."""
    seen = []
    for label in LABEL_RE.findall(text):
        if label not in seen:
            seen.append(label)
    return seen


def clean_name(name):
    name = re.sub(r"\s+", " ", str(name or "")).strip().strip(":").strip()
    return name[:MAX_NAME_CHARS]


def parse_names(spec, labels):
    """'Ana,Luis' (order of appearance) or 'SPEAKER_01=Luis,SPEAKER_00=Ana'."""
    if not spec or not spec.strip():
        return {}
    items = [item.strip() for item in spec.split(",")]
    if any("=" in item for item in items):
        mapping = {}
        for item in items:
            if not item:
                continue
            label, sep, name = item.partition("=")
            label = label.strip().upper()
            if not sep or not re.fullmatch(r"SPEAKER_\d+", label):
                raise ValueError(f"Expected SPEAKER_NN=Name, got {item!r}")
            if clean_name(name):
                mapping[label] = clean_name(name)
        return mapping
    mapping = {}
    for label, name in zip(labels, items):  # extra names (more than speakers) are ignored
        if clean_name(name):  # "Ana,,Luis" leaves the second speaker unnamed
            mapping[label] = clean_name(name)
    return mapping


def load_names_file(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object like {{\"SPEAKER_00\": \"Ana\"}}")
    return {label.upper(): clean_name(name) for label, name in data.items() if clean_name(name)}


def _parse_guess(reply, labels):
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    if not isinstance(data, dict):
        return {}
    return {label: clean_name(data[label]) for label in labels
            if isinstance(data.get(label), str) and clean_name(data[label])}


def guess_names(text, client, model=None, log=print):
    """Ask the AI model for names it can read from the conversation. Returns {label: name}."""
    labels = labels_in_order(text)
    if not labels:
        return {}
    sample = text[:GUESS_SAMPLE_CHARS]
    log(f"Guessing names for {len(labels)} speaker(s) with {model or analysis.default_model()}...")
    reply = analysis.chat(
        client, model or analysis.default_model(), GUESS_PROMPT,
        f"Labels: {', '.join(labels)}\n\nTranscript:\n\n{sample}",
    )
    return _parse_guess(reply, labels)


def apply_names(text, mapping):
    if not mapping:
        return text
    return LABEL_RE.sub(lambda m: mapping.get(m.group(1), m.group(1)), text)


def resolve(text, names=None, names_file=None, guess=False, client=None, model=None, log=print):
    """Combine every source of names for this transcript. Explicit names win."""
    labels = labels_in_order(text)
    if not labels:
        if names or names_file or guess:
            log("No SPEAKER_NN labels in this transcript (diarization off?): speaker names skipped.")
        return {}
    mapping = {}
    if guess:
        if client is None:
            log("Guessing speaker names needs the AI client (OPENAI_API_KEY): skipped.")
        else:
            guessed = guess_names(text, client, model, log)
            log(f"Guessed: {guessed or 'no names were clear'}")
            mapping.update(guessed)
    if names_file:
        mapping.update(load_names_file(names_file))
    if names:
        mapping.update(parse_names(names, labels))
    return {label: name for label, name in mapping.items() if label in labels}


def save_mapping(mapping, directory):
    path = os.path.join(directory, "speakers.json")
    existing = {}
    if os.path.isfile(path):
        try:
            existing = load_names_file(path)
        except (ValueError, json.JSONDecodeError):
            existing = {}
    existing.update(mapping)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)
    return path


def rename_files(paths, mapping):
    """Rewrite transcript files in place. Returns the paths that changed."""
    changed = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            text = f.read()
        new = apply_names(text, mapping)
        if new != text:
            with open(path, "w", encoding="utf-8") as f:
                f.write(new)
            changed.append(path)
    return changed


def sibling_files(path):
    """A transcript plus its .txt/.srt/.vtt siblings, if present."""
    stem, ext = os.path.splitext(path)
    files = [path]
    for other in (".txt", ".srt", ".vtt"):
        candidate = stem + other
        if other != ext.lower() and os.path.isfile(candidate):
            files.append(candidate)
    return files


def main():
    parser = argparse.ArgumentParser(description="Replace SPEAKER_NN labels in transcripts with real names")
    parser.add_argument("files", nargs="+", help="transcript .txt or .srt files (the sibling is included)")
    parser.add_argument("--names", help="'Ana,Luis' in order of appearance, or 'SPEAKER_01=Luis,SPEAKER_00=Ana'")
    parser.add_argument("--names-file", help="JSON file mapping labels to names")
    parser.add_argument("--guess", action="store_true", help="Let the AI model find names in the conversation")
    parser.add_argument("--analysis-model", help="Model for --guess (default: AUDIOBAKED_ANALYSIS_MODEL or o4-mini)")
    args = parser.parse_args()
    if not (args.names or args.names_file or args.guess):
        parser.error("give --names, --names-file or --guess")

    client = None
    if args.guess:
        from dotenv import load_dotenv
        from openai import OpenAI
        load_dotenv()
        if not os.getenv("OPENAI_API_KEY"):
            parser.error("--guess needs OPENAI_API_KEY")
        client = OpenAI()

    for path in args.files:
        files = sibling_files(path)
        with open(files[0], encoding="utf-8") as f:
            text = f.read()
        mapping = resolve(text, args.names, args.names_file, args.guess, client, args.analysis_model)
        if not mapping:
            print(f"{path}: no names to apply")
            continue
        changed = rename_files(files, mapping)
        saved = save_mapping(mapping, os.path.dirname(os.path.abspath(path)))
        print(f"{path}: {mapping} -> {len(changed)} file(s) updated, mapping saved to {saved}")


if __name__ == "__main__":
    main()
