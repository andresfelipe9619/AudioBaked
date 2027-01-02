"""Tell a webhook when a recording is finished (Slack-compatible).

Set AUDIOBAKED_WEBHOOK_URL (or pass --notify URL to main.py) to a Slack incoming
webhook, a Discord webhook with /slack at the end, or any URL that takes a JSON
POST (n8n, Zapier, Make, your own server). The body is

    {"text": "✅ call is ready (2 min 30 s) ...", "audiobaked": {...details...}}

Slack and Discord show "text"; other tools can read the "audiobaked" object.
A failed webhook is reported and never stops the work.
"""
import json
import os
import re
import threading
import urllib.error
import urllib.parse
import urllib.request

ENV = "AUDIOBAKED_WEBHOOK_URL"
PUBLIC_URL_ENV = "AUDIOBAKED_PUBLIC_URL"
TIMEOUT = 10
SUMMARY_CHARS = 500
ICONS = {"done": "✅", "failed": "❌", "cancelled": "⏹️"}
WORDS = {"done": "is ready", "failed": "failed", "cancelled": "was cancelled"}


def webhook_url(value=None):
    """The webhook to use: value, else AUDIOBAKED_WEBHOOK_URL. Raises ValueError unless http(s)."""
    url = (value if value is not None else os.getenv(ENV, "")).strip()
    if not url:
        return None
    if urllib.parse.urlsplit(url).scheme not in ("http", "https") or not urllib.parse.urlsplit(url).netloc:
        raise ValueError(f"The webhook must be an http(s) URL, not {url!r}")
    return url


def public_url():
    """Where people open the web UI (AUDIOBAKED_PUBLIC_URL), for links; None without it."""
    url = os.getenv(PUBLIC_URL_ENV, "").strip().rstrip("/")
    return url if urllib.parse.urlsplit(url).scheme in ("http", "https") else None


def analysis_summary(execution_dir, name):
    """The Summary section of <name>_analysis.md (else its first paragraph), cut to SUMMARY_CHARS."""
    try:
        with open(os.path.join(execution_dir, f"{name}_analysis.md"), encoding="utf-8") as f:
            text = f.read()
    except (OSError, TypeError):
        return None
    match = re.search(r"^#+\s*(summary|resumen)\s*$(.*?)(?=^#|\Z)", text, re.I | re.M | re.S)
    body = match.group(2) if match else re.sub(r"^#.*$", "", text, flags=re.M)
    body = next((p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()), "")
    if len(body) > SUMMARY_CHARS:
        body = body[:SUMMARY_CHARS].rsplit(" ", 1)[0] + "…"
    return body or None


def _duration(seconds):
    if seconds is None:
        return None
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes} min {seconds} s" if seconds else f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min"


def payload(name, status, source=None, files=(), error=None, seconds=None, summary=None, links=None):
    """The JSON body. links: {"editor": url, "files": {filename: url}} when the web UI is reachable."""
    links = links or {}
    took = _duration(seconds)
    lines = [f"{ICONS.get(status, 'ℹ️')} *{name}* {WORDS.get(status, status)}" + (f" ({took})" if took else "")]
    if source and source != name:
        lines.append(f"Source: {source}")
    if error and status != "done":
        lines.append(f"Error: {error[:300]}")
    if summary:
        lines.append(summary)
    if links.get("editor"):
        lines.append(f"<{links['editor']}|Open in the editor>")
    if files:
        file_links = links.get("files") or {}
        lines.append("Files: " + ", ".join(f"<{file_links[f]}|{f}>" if f in file_links else f for f in files))
    return {"text": "\n".join(lines), "audiobaked": {
        "recording": name, "status": status, "source": source, "files": list(files), "error": error,
        "seconds": None if seconds is None else round(seconds, 1), "summary": summary,
        "editor_url": links.get("editor"), "file_urls": links.get("files") or {}}}


def send(url, body, timeout=TIMEOUT):
    """POST body as JSON. Returns None when it worked, else a short error (never raises)."""
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST", headers={
        "Content-Type": "application/json", "User-Agent": "AudioBaked"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read(1024)
        return None
    except urllib.error.HTTPError as e:
        return f"HTTP {e.code}"
    except Exception as e:  # DNS, refused, timeout, TLS...
        return str(getattr(e, "reason", None) or e) or e.__class__.__name__


def send_later(url, body, report=print):
    """send() in a background thread, so a slow webhook never holds up the next job."""
    def run():
        problem = send(url, body)
        if problem:
            report(f"Webhook failed: {problem}")
    thread = threading.Thread(target=run, name="audiobaked-webhook", daemon=True)
    thread.start()
    return thread
