"""Translate a transcript's segments with the AI model, keeping their timings.

Segments are sent in numbered batches as JSON and come back in the same
order, so every translated line keeps its start/end time and speaker.
Whisper's own "translate" task only targets English and loses diarization
alignment; this works for any language the model knows.
"""
import json
import re

from audiobaked import analysis
BATCH = 60  # segments per request

PROMPT = """You translate video subtitles into the language with code "{lang}".

You get a JSON object {{"items": [{{"i": 0, "text": "..."}}, ...]}}. Translate every
"text" so it reads naturally as a subtitle: keep the meaning and tone, keep names,
brands and technical terms as they are, and don't merge or split items.

Reply with only JSON in the same shape: {{"items": [{{"i": 0, "text": "..."}}, ...]}},
one item per input item, with the same "i" values."""

LANG_RE = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{2,4})?$")


def parse_languages(spec):
    """'en, fr,pt-BR' -> ['en', 'fr', 'pt-BR']. Raises ValueError on a bad code."""
    langs = []
    for part in (spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if not LANG_RE.match(part):
            raise ValueError(f"Not a language code: {part!r} (use e.g. en, es, pt-BR)")
        if part not in langs:
            langs.append(part)
    return langs


def _parse(reply):
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    out = {}
    for item in data.get("items", []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and isinstance(item.get("i"), int) and str(item.get("text", "")).strip():
            out[item["i"]] = re.sub(r"\s+", " ", str(item["text"])).strip()
    return out


def _request(client, model, lang, items):
    payload = json.dumps({"items": [{"i": i, "text": t} for i, t in items]}, ensure_ascii=False)
    return _parse(analysis.chat(client, model, PROMPT.format(lang=lang), payload))


def translate_segments(segments, lang, client, model=None, batch=BATCH, log=print):
    """Returns new segments (same times and speakers, translated text, no word timings).
    Lines the model leaves out are retried once, then kept in the original language."""
    model = model or analysis.default_model()
    texts = [str(s.get("text", "")).strip() for s in segments]
    todo = [(i, t) for i, t in enumerate(texts) if t]
    done = {}
    batches = [todo[k:k + batch] for k in range(0, len(todo), batch)]
    for n, items in enumerate(batches, 1):
        if len(batches) > 1:
            log(f"Translating to {lang}: part {n}/{len(batches)}...")
        done.update(_request(client, model, lang, items))
    missing = [(i, t) for i, t in todo if i not in done]
    if missing:
        done.update(_request(client, model, lang, missing))
        still = [i for i, _ in missing if i not in done]
        if still:
            log(f"{len(still)} line(s) could not be translated to {lang}; kept as they were.")
    return [{"start": s["start"], "end": s["end"], "speaker": s.get("speaker"),
             "text": done.get(i, texts[i]), "words": []} for i, s in enumerate(segments)]
