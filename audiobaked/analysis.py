"""Transcript analysis with chunking (map-reduce) for long transcripts.

Short transcripts are analyzed in one request. Long ones are split into chunks
on line boundaries; each chunk is turned into detailed notes ("map"), and the
notes are combined into the final report ("reduce"), which follows the user's
system prompt. If the notes themselves are too long, they are merged in groups
first, as many rounds as needed.

This module has no third-party imports: pass in any client with an OpenAI-style
``chat.completions.create``.
"""
import os
import re

DEFAULT_MODEL = "o4-mini"
DEFAULT_CHUNK_CHARS = 20_000
MIN_CHUNK_CHARS = 1_000
MAX_MERGE_ROUNDS = 5

MAP_PROMPT = """You are taking detailed notes on one part of a longer transcript.
Another step will combine the notes from every part into a final report that
follows these instructions:

---
{instructions}
---

Write notes for THIS part only, in Markdown bullets. Capture everything the final
report could need: key points and arguments, decisions, action items (with who
owns them), names, numbers, dates, prices and estimates, open questions and
risks. Keep speaker labels where they matter. Be specific and keep details;
do not write the final report and do not add an introduction or conclusion."""

MERGE_PROMPT = """You are merging notes taken on consecutive parts of one transcript.
Combine them into one set of Markdown notes in chronological order. Remove
repetition but keep every distinct fact, decision, action item (with owner),
name, number and open question. Do not write a final report."""


PROMPTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "prompts")
DEFAULT_PRESET = "general"
PRESET_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def preset_dirs():
    """Your own presets (AUDIOBAKED_PROMPTS_DIR) first, then the built-in prompts/ folder."""
    dirs = []
    if os.getenv("AUDIOBAKED_PROMPTS_DIR"):
        dirs.append(os.path.expanduser(os.getenv("AUDIOBAKED_PROMPTS_DIR")))
    dirs.append(PROMPTS_DIR)
    return dirs


def list_presets():
    names = set()
    for directory in preset_dirs():
        if os.path.isdir(directory):
            names.update(n[:-3] for n in os.listdir(directory)
                         if n.endswith(".md") and PRESET_NAME_RE.match(n[:-3]))
    return sorted(names)


def load_preset(name):
    name = (name or "").strip().lower()
    if not PRESET_NAME_RE.match(name):
        raise ValueError(f"Invalid preset name: {name!r}")
    for directory in preset_dirs():
        path = os.path.join(directory, f"{name}.md")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return f.read().strip()
    raise ValueError(f"Unknown preset {name!r}. Available: {', '.join(list_presets())}")


def resolve_system_prompt(preset=None, prompt_file=None):
    """Returns (prompt, source). Precedence: --prompt-file, --preset,
    OPENAI_SYSTEM_PROMPT, AUDIOBAKED_PRESET, then the "general" preset."""
    if prompt_file:
        with open(prompt_file, encoding="utf-8") as f:
            return f.read().strip(), f"file {prompt_file}"
    if preset:
        return load_preset(preset), f"preset {preset}"
    if os.getenv("OPENAI_SYSTEM_PROMPT"):
        return os.getenv("OPENAI_SYSTEM_PROMPT"), "OPENAI_SYSTEM_PROMPT"
    env_preset = os.getenv("AUDIOBAKED_PRESET") or DEFAULT_PRESET
    return load_preset(env_preset), f"preset {env_preset}"


def default_model():
    return os.getenv("AUDIOBAKED_ANALYSIS_MODEL") or DEFAULT_MODEL


def instructions_role():
    """OpenAI's own API takes instructions as "developer"; other OpenAI-compatible
    servers (Ollama, LM Studio, OpenRouter...) expect the classic "system" role."""
    return "system" if os.getenv("OPENAI_BASE_URL") else "developer"


def default_chunk_chars():
    value = os.getenv("AUDIOBAKED_CHUNK_CHARS")
    return int(value) if value else DEFAULT_CHUNK_CHARS


def _split_long_line(line, max_chars):
    """Split one over-long line at sentence ends, then hard-wrap if needed."""
    pieces, buf = [], ""
    for sentence in re.split(r"(?<=[.!?…])\s+", line):
        while len(sentence) > max_chars:  # a single "sentence" longer than a chunk
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        candidate = f"{buf} {sentence}".strip() if buf else sentence
        if len(candidate) > max_chars:
            pieces.append(buf)
            buf = sentence
        else:
            buf = candidate
    if buf:
        pieces.append(buf)
    return pieces


def chunk_text(text, max_chars):
    """Split text into chunks of at most max_chars, on line boundaries when possible."""
    max_chars = max(int(max_chars), MIN_CHUNK_CHARS)
    chunks, current, size = [], [], 0
    for line in text.splitlines():
        parts = [line] if len(line) <= max_chars else _split_long_line(line, max_chars)
        for part in parts:
            extra = len(part) + (1 if current else 0)
            if current and size + extra > max_chars:
                chunks.append("\n".join(current))
                current, size = [], 0
                extra = len(part)
            current.append(part)
            size += extra
    if current:
        chunks.append("\n".join(current))
    return [c for c in chunks if c.strip()]


def chat(client, model, instructions, content):
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": instructions_role(), "content": instructions},
            {"role": "user", "content": content},
        ],
    )
    from audiobaked import costs  # here, not at the top: costs imports this module
    costs.record(response)
    return (response.choices[0].message.content or "").strip()


def _merge_until_fits(client, model, notes, max_chars, log):
    """Merge notes in groups until all of them fit in one request."""
    round_no = 0
    while len(notes) > 1 and len("\n\n".join(notes)) > max_chars:
        round_no += 1
        groups, group, size = [], [], 0
        for note in notes:
            if group and size + len(note) > max_chars:
                groups.append(group)
                group, size = [], 0
            group.append(note)
            size += len(note)
        groups.append(group)
        if len(groups) == len(notes) or round_no > MAX_MERGE_ROUNDS:
            break  # notes can't be grouped any smaller: send them as they are
        log(f"Merging {len(notes)} sets of notes into {len(groups)} (round {round_no})...")
        notes = [
            chat(client, model, MERGE_PROMPT, "\n\n".join(group)) if len(group) > 1 else group[0]
            for group in groups
        ]
    return notes


def analyze(text, client, model=None, system_prompt="", chunk_chars=None, log=print, context=None):
    """Analyze a transcript. Returns (analysis, notes), notes is None if not chunked.
    context: facts about the whole recording (e.g. speaker stats), given with the final request."""
    extra = f"Facts measured from the recording's timings:\n{context.strip()}\n\n" if context and context.strip() else ""
    model = model or default_model()
    chunk_chars = chunk_chars or default_chunk_chars()
    text = text.strip()
    if not text:
        raise ValueError("The transcript is empty.")

    chunks = chunk_text(text, chunk_chars)
    if len(chunks) == 1:
        return chat(client, model, system_prompt, f"{extra}Analyze this transcript:\n\n{text}"), None

    log(f"Long transcript ({len(text):,} characters): analyzing in {len(chunks)} chunks...")
    map_prompt = MAP_PROMPT.format(instructions=system_prompt)
    notes = []
    for i, chunk in enumerate(chunks, 1):
        log(f"Chunk {i}/{len(chunks)}...")
        part = chat(client, model, map_prompt, f"Transcript part {i} of {len(chunks)}:\n\n{chunk}")
        notes.append(f"## Part {i} of {len(chunks)}\n\n{part}")

    merged = _merge_until_fits(client, model, notes, chunk_chars, log)
    log("Writing the final analysis...")
    analysis = chat(
        client, model, system_prompt,
        extra + "Analyze this transcript. It was long, so here are detailed notes taken on its "
        "consecutive parts, in order. Base the analysis on all of them:\n\n" + "\n\n".join(merged),
    )
    return analysis, "\n\n".join(notes)
