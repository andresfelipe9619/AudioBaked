"""Ask your recordings: search every transcript in output/ and answer with sources.

    python ask.py "what did the client say about the budget?"
    python ask.py "precio" --search-only            # just the matching passages, no AI
    python ask.py "next steps" --recording client_call

Search is keyword-based (BM25) and runs locally. With OPENAI_API_KEY, the AI
first adds search terms (synonyms, other languages: an English question finds
a Spanish meeting), then answers from the best passages, citing them as [1],
[2]... with the recording and time, so every claim can be checked.
"""
import argparse
import json
import math
import os
import re
import unicodedata
from collections import Counter

from audiobaked import analysis
from audiobaked import reels
PASSAGE_CHARS = 700
WHOLE_CHARS = 60_000  # one recording up to this size is answered from all of it, not the best passages
WHOLE_PASSAGE_CHARS = 0  # ...one line per passage, so a citation plays exactly its line
STOPWORDS = set("""
a al algo and are as at be but by de del do el en es esa ese eso esta este esto for from fue
ha han hay he i if in is it la las le les lo los me mi more muy my no not o of on or para
pero por que qué se ser si sí sin so su sus that the their them there they this to tu un una
uno was we were what when where which who why will with y ya yo you your
""".split())

EXPAND_PROMPT = """You help search meeting and video transcripts.

Given a question, list 5-15 words or short phrases likely to appear in the part
of a transcript that answers it: key terms, synonyms, and their translations
(at least English and Spanish, plus the question's own language).

Reply with only JSON: {"keywords": ["...", "..."]}"""

ANSWER_PROMPT = """You answer questions about recordings using only the transcript passages given.

Each passage is numbered [n] and names its recording and time. Cite every claim
with its passage number, like [2] or [1][3]. If the passages don't contain the
answer, say so plainly instead of guessing. Answer in the language of the
question, concisely."""


def fold(text):
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def terms(text):
    return [t for t in re.findall(r"\w+", fold(text)) if len(t) > 1 and t not in STOPWORDS]


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def find_recordings(output_dir):
    """Every <output_dir>/<name>/<name>.txt, with its timed segments when available."""
    found = []
    if not os.path.isdir(output_dir):
        return found
    for name in sorted(os.listdir(output_dir)):
        folder = os.path.join(output_dir, name)
        txt = os.path.join(folder, f"{name}.txt")
        if not os.path.isfile(txt):
            continue
        source = _load_json(os.path.join(folder, "source.json")) or {}
        found.append({
            "name": name, "dir": folder, "txt": txt,
            "segments": os.path.join(folder, f"{name}_segments.json"),
            "speakers": _load_json(os.path.join(folder, "speakers.json")) or {},
            "title": source.get("title") if isinstance(source, dict) else None,
        })
    return found


def _lines(rec):
    """(time or None, 'Speaker: text') for each line of a recording."""
    segments = _load_json(rec["segments"])
    if isinstance(segments, list) and segments:
        names = rec["speakers"] if isinstance(rec["speakers"], dict) else {}
        out = []
        for s in segments:
            text = str(s.get("text", "")).strip()
            if text:
                who = s.get("speaker")
                out.append((float(s.get("start", 0)), f"{names.get(who, who)}: {text}" if who else text))
        return out
    with open(rec["txt"], encoding="utf-8") as f:
        return [(None, line.strip()) for line in f if line.strip()]


def passages(recordings, size_chars=PASSAGE_CHARS, overlap=True):
    """Windows of consecutive lines (~size_chars), overlapping by one line unless overlap=False."""
    out = []
    for rec in recordings:
        lines = _lines(rec)
        i = 0
        while i < len(lines):
            j, size = i, 0
            while j < len(lines) and (size < size_chars or j == i):
                size += len(lines[j][1]) + 1
                j += 1
            out.append({"recording": rec["name"], "title": rec["title"], "time": lines[i][0],
                        "text": "\n".join(text for _, text in lines[i:j])})
            if j >= len(lines):
                break
            i = j - 1 if overlap and j - 1 > i else j
    return out


def search(question, items, extra_terms=(), top=8):
    """BM25 ranking. Words of the question weigh double the AI's extra terms."""
    query = Counter({t: 2.0 for t in terms(question)})
    for phrase in extra_terms:
        for t in terms(phrase):
            query[t] = max(query[t], 1.0)
    if not query or not items:
        return []
    docs = [Counter(terms(p["text"])) for p in items]
    lengths = [sum(d.values()) for d in docs]
    avg = sum(lengths) / len(lengths) or 1
    df = Counter(t for d in docs for t in set(d) if t in query)
    n, k1, b = len(docs), 1.5, 0.75
    scored = []
    for p, d, length in zip(items, docs, lengths):
        score = 0.0
        for t, weight in query.items():
            if d[t]:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += weight * idf * d[t] * (k1 + 1) / (d[t] + k1 * (1 - b + b * length / avg))
        if score > 0:
            scored.append(dict(p, score=round(score, 3)))
    scored.sort(key=lambda p: -p["score"])
    return scored[:top]


def expand(question, client, model):
    reply = analysis.chat(client, model, EXPAND_PROMPT, question)
    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    try:
        words = json.loads(match.group(0)).get("keywords", []) if match else []
    except (ValueError, AttributeError):
        return []
    return [str(w)[:60] for w in words if isinstance(w, (str, int, float))][:20]


def label(p):
    when = f" @ {reels.fmt_ts(p['time'])}" if p.get("time") is not None else ""
    return f"{p['recording']}{when}"


def answer(question, hits, client, model):
    sources = "\n\n".join(f"[{i}] {label(p)}\n{p['text']}" for i, p in enumerate(hits, 1))
    return analysis.chat(client, model, ANSWER_PROMPT, f"Passages:\n\n{sources}\n\nQuestion: {question}")


def cited_numbers(text):
    return {int(n) for n in re.findall(r"\[(\d+)\]", text or "")}


def ask(question, output_dir="output", client=None, model=None, top=8, recording=None):
    """Returns {"answer": str or None, "sources": [passage...], "terms": [...], "whole": bool}.
    With one recording that fits in WHOLE_CHARS and an AI client, the answer reads all of it (in
    order), so questions like "what did Ana say?" see everything, not only matching words."""
    recordings = find_recordings(output_dir)
    if recording:
        recordings = [r for r in recordings if r["name"] == recording]
    items = passages(recordings)
    if client and recording and items and sum(len(p["text"]) for p in items) <= WHOLE_CHARS:
        small = passages(recordings, WHOLE_PASSAGE_CHARS, overlap=False)
        reply = answer(question, small, client, model)
        return {"answer": reply, "sources": small, "terms": [], "recordings": len(recordings), "whole": True}
    extra = expand(question, client, model) if client else []
    hits = search(question, items, extra, top)
    reply = answer(question, hits, client, model) if client and hits else None
    return {"answer": reply, "sources": hits, "terms": extra, "recordings": len(recordings), "whole": False}


def main():
    from dotenv import load_dotenv
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask questions across your AudioBaked transcripts.")
    parser.add_argument("question")
    parser.add_argument("--output-dir", default="output", help="Where the transcripts are (default: output)")
    parser.add_argument("--recording", help="Only search this recording (its folder name)")
    parser.add_argument("--top", type=int, default=8, help="Passages to use (default 8)")
    parser.add_argument("--search-only", action="store_true", help="Show matching passages; no AI")
    parser.add_argument("--analysis-model", default=None, help="Model (default: AUDIOBAKED_ANALYSIS_MODEL or o4-mini)")
    args = parser.parse_args()

    client = None
    if not args.search_only and os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    elif not args.search_only:
        print("OPENAI_API_KEY not set: showing matching passages only.\n")
    model = args.analysis_model or analysis.default_model()
    result = ask(args.question, args.output_dir, client, model, max(1, args.top), args.recording)
    if not result["recordings"]:
        parser.exit(1, f"No transcripts found in {args.output_dir}/.\n")
    if not result["sources"]:
        parser.exit(0, "Nothing in your transcripts matches that question.\n")
    if result["answer"]:
        print(result["answer"] + "\n\nSources:")
    cited = cited_numbers(result["answer"]) if result.get("whole") else None
    for i, p in enumerate(result["sources"], 1):
        if cited is not None and i not in cited:
            continue  # the whole recording was sent: list only the passages the answer cites
        print(f"[{i}] {label(p)}" + (f" — {p['title']}" if p.get("title") else ""))
        if not result["answer"]:
            print("    " + p["text"].replace("\n", "\n    ") + "\n")


if __name__ == "__main__":
    main()
