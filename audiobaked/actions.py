"""Structured action items: who does what, by when.

Extracts the commitments made in a transcript as data, and writes them as
<name>_actions.json and <name>_actions.csv. The CSV imports straight into
Notion (as a database), Google Sheets, Excel or Trello (via CSV import).

Long transcripts are split with the same chunking as the analysis; items from
every chunk are combined and duplicates dropped. Like analysis.py, this module
takes any client with an OpenAI-style chat.completions.create.
"""
import csv
import json
import re

from audiobaked import analysis
FIELDS = ["task", "owner", "due", "priority", "notes"]
PRIORITIES = {"high", "medium", "low"}

PROMPT = """You extract action items from a transcript.

An action item is a concrete task that someone committed to, was asked to do, or
that the group agreed must be done. Ignore ideas nobody took on, and things that
were already finished.

Reply with only a JSON object, no prose, shaped like:
{"action_items": [{"task": "...", "owner": "...", "due": "...", "priority": "...", "notes": "..."}]}

- task: what has to be done, as a short imperative sentence.
- owner: the person's name or speaker label exactly as in the transcript, or null.
- due: the deadline as stated ("Friday", "before the launch", "2027-01-15"), or null.
- priority: "high", "medium" or "low" when the transcript makes it clear, else null.
- notes: one short line of useful context, or null.

Never invent owners or dates. Write task and notes in the same language as the
transcript. If there are no action items, reply {"action_items": []}."""


def _clean(value, limit=300):
    if value is None:
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    if not value or value.lower() in ("null", "none", "n/a", "-", "—"):
        return None
    return value[:limit]


def parse_items(reply):
    """Read the model's reply leniently: an object with action_items, or a bare list."""
    reply = reply or ""
    data = None
    # Try whichever JSON value starts first: an object or a bare list.
    patterns = [r"\{.*\}", r"\[.*\]"]
    if 0 <= reply.find("[") < reply.find("{") or (reply.find("{") < 0 <= reply.find("[")):
        patterns.reverse()
    for pattern in patterns:
        match = re.search(pattern, reply, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                break
            except json.JSONDecodeError:
                continue
    if isinstance(data, dict):
        data = data.get("action_items", data.get("items", [data] if "task" in data else None))
    if not isinstance(data, list):
        return []
    items = []
    for raw in data:
        if not isinstance(raw, dict):
            continue
        item = {field: _clean(raw.get(field)) for field in FIELDS}
        if not item["task"]:
            continue
        if item["priority"]:
            item["priority"] = item["priority"].lower()
            if item["priority"] not in PRIORITIES:
                item["priority"] = None
        items.append(item)
    return items


def _key(item):
    return re.sub(r"[^\w]+", " ", item["task"].lower()).strip()


def merge_items(groups):
    """Combine items from several chunks, dropping duplicates (same task text).
    A duplicate fills in fields the first copy was missing."""
    merged, index = [], {}
    for items in groups:
        for item in items:
            key = _key(item)
            if key in index:
                kept = index[key]
                for field in FIELDS:
                    if not kept[field] and item[field]:
                        kept[field] = item[field]
                continue
            index[key] = dict(item)
            merged.append(index[key])
    return merged


def extract(text, client, model=None, chunk_chars=None, log=print):
    """Returns a list of {task, owner, due, priority, notes} dicts."""
    model = model or analysis.default_model()
    text = text.strip()
    if not text:
        raise ValueError("The transcript is empty.")
    chunks = analysis.chunk_text(text, chunk_chars or analysis.default_chunk_chars())
    groups = []
    for i, chunk in enumerate(chunks, 1):
        if len(chunks) > 1:
            log(f"Action items: chunk {i}/{len(chunks)}...")
        label = f"Transcript part {i} of {len(chunks)}" if len(chunks) > 1 else "Transcript"
        groups.append(parse_items(analysis.chat(client, model, PROMPT, f"{label}:\n\n{chunk}")))
    return merge_items(groups)


def write_json(items, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"action_items": items}, f, ensure_ascii=False, indent=2)
    return path


def write_csv(items, path):
    # utf-8-sig: Excel then reads accents (á, ñ) correctly; Notion and Sheets ignore the BOM.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for item in items:
            writer.writerow({field: item.get(field) or "" for field in FIELDS})
    return path
