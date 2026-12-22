"""Estimate, cap and report what the AI steps cost.

Before any request, AudioBaked counts the requests each AI step will make
and the tokens they carry, and prices them with the table below. After the
steps run, the real token counts the API reports are added up.

Prices are USD per 1M tokens, as published by OpenAI when this table was
written. They change: set AUDIOBAKED_PRICE_IN / AUDIOBAKED_PRICE_OUT (USD
per 1M tokens) to override them for any model, including other providers'.
"""
import os

from audiobaked import analysis
PRICES_UPDATED = "2025"
# model prefix -> (input, output) USD per 1M tokens. Longest matching prefix wins.
PRICES = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "o4-mini": (1.10, 4.40),
    "o3-mini": (1.10, 4.40),
    "o3": (2.00, 8.00),
}
# Reasoning models bill hidden "thinking" tokens as output; assume this many per visible one.
REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5")
REASONING_FACTOR = 3

PROMPT_TOKENS = 400        # instructions sent with each request
OUT_REPORT = 1500          # a final report
OUT_NOTES = 1200           # notes on one chunk
OUT_LIST = 400             # action items, chapters or clips for one chunk
OUT_NAMES = 100

# Running totals of what the API reported (filled in by analysis.chat).
USAGE = {"requests": 0, "input": 0, "output": 0}


def tokens(text):
    """Token count: exact with tiktoken if installed, else about 1 token per 3.6 characters."""
    try:
        import tiktoken
        return len(tiktoken.get_encoding("o200k_base").encode(text))
    except Exception:  # not installed, or no encoding data offline
        return int(len(text) / 3.6) + 1


def price(model):
    """(input, output) USD per 1M tokens, or None if unknown."""
    env_in, env_out = os.getenv("AUDIOBAKED_PRICE_IN"), os.getenv("AUDIOBAKED_PRICE_OUT")
    if env_in and env_out:
        return float(env_in), float(env_out)
    if os.getenv("OPENAI_BASE_URL"):  # another provider: the OpenAI table doesn't apply
        return None
    model = (model or "").lower()
    matches = [p for p in PRICES if model.startswith(p)]
    return PRICES[max(matches, key=len)] if matches else None


def is_reasoning(model):
    return (model or "").lower().startswith(REASONING_PREFIXES)


def plan(text, model, steps, chunk_chars=None, languages=0):
    """Requests and tokens per AI step. steps: names among analysis, action_items,
    chapters, clips, translate, guess_names. Returns a list of dicts."""
    chunk_chars = chunk_chars or analysis.default_chunk_chars()
    chunks = analysis.chunk_text(text, chunk_chars) if text.strip() else []
    n = max(1, len(chunks))
    text_tokens = tokens(text)
    rows = []

    def add(step, requests, tok_in, tok_out):
        rows.append({"step": step, "requests": requests, "input": tok_in, "output": tok_out})

    if "guess_names" in steps:
        add("speaker names", 1, tokens(text[:20_000]) + PROMPT_TOKENS, OUT_NAMES)
    if "translate" in steps and languages:
        per_lang = int(text_tokens * 1.3)  # JSON wrapping
        batches = max(1, -(-text.count("\n") // 60))
        add(f"translation ×{languages}", batches * languages,
            (per_lang + PROMPT_TOKENS * batches) * languages, per_lang * languages)
    if "analysis" in steps:
        if n == 1:
            add("analysis", 1, text_tokens + PROMPT_TOKENS, OUT_REPORT)
        else:
            notes = n * OUT_NOTES
            merges = 1 if notes * 3.6 > chunk_chars else 0
            add("analysis", n + 1 + merges, text_tokens + PROMPT_TOKENS * (n + 1 + merges) + notes * (1 + merges),
                notes + OUT_REPORT + merges * OUT_NOTES)
    timed = int(text_tokens * 1.1)  # chapters and clips read [m:ss] timestamps too
    if "action_items" in steps:
        add("action items", n, text_tokens + PROMPT_TOKENS * n, OUT_LIST * n)
    if "chapters" in steps:
        add("chapters", n, timed + PROMPT_TOKENS * n, OUT_LIST * n)
    if "clips" in steps:
        add("clips", n, timed + PROMPT_TOKENS * n, OUT_LIST * n)
    return rows


def cost(model, tok_in, tok_out, reasoning=True):
    """USD, or None if the model's price is unknown."""
    p = price(model)
    if p is None:
        return None
    factor = REASONING_FACTOR if reasoning and is_reasoning(model) else 1
    return (tok_in * p[0] + tok_out * factor * p[1]) / 1_000_000


def estimate(text, model, steps, chunk_chars=None, languages=0):
    rows = plan(text, model, steps, chunk_chars, languages)
    total_in = sum(r["input"] for r in rows)
    total_out = sum(r["output"] for r in rows)
    return {"rows": rows, "requests": sum(r["requests"] for r in rows), "input": total_in,
            "output": total_out, "usd": cost(model, total_in, total_out), "model": model}


def fmt_usd(value):
    if value is None:
        return "unknown price"
    return f"${value:.4f}" if value < 0.01 else f"${value:.2f}"


def describe(est):
    lines = [f"{r['step']}: {r['requests']} request(s), ~{r['input']:,} in / ~{r['output']:,} out tokens"
             for r in est["rows"]]
    note = " (incl. ~3× hidden reasoning tokens)" if is_reasoning(est["model"]) else ""
    lines.append(f"total: ~{est['input']:,} in / ~{est['output']:,} out tokens → ≈ {fmt_usd(est['usd'])}"
                 f" with {est['model']}{note}")
    return lines


def record(response):
    """Add a chat completion's reported usage to USAGE."""
    USAGE["requests"] += 1
    usage = getattr(response, "usage", None)
    if usage is not None:
        USAGE["input"] += getattr(usage, "prompt_tokens", 0) or 0
        USAGE["output"] += getattr(usage, "completion_tokens", 0) or 0


def reset():
    USAGE.update(requests=0, input=0, output=0)
