import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from audiobaked import notify


@pytest.fixture
def hook():
    """A local webhook that records what it gets. .status sets the reply code."""
    got = []

    class Handler(BaseHTTPRequestHandler):
        status = 200

        def do_POST(self):
            got.append((self.headers["Content-Type"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(Handler.status)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}/hook", got=got, handler=Handler)
    server.shutdown()


def test_webhook_url(monkeypatch):
    monkeypatch.delenv(notify.ENV, raising=False)
    assert notify.webhook_url() is None and notify.webhook_url(" ") is None
    monkeypatch.setenv(notify.ENV, "https://hooks.slack.com/services/x")
    assert notify.webhook_url() == "https://hooks.slack.com/services/x"
    assert notify.webhook_url("http://n8n.local/h") == "http://n8n.local/h"  # the flag wins
    for bad in ("file:///etc/passwd", "hooks.slack.com/x", "https://"):
        with pytest.raises(ValueError):
            notify.webhook_url(bad)


def test_payload():
    body = notify.payload("call", "done", source="call.mp4", files=["call.txt", "call.srt"], seconds=150,
                          summary="We agreed on the budget.",
                          links={"editor": "http://h/edit/call", "files": {"call.txt": "http://h/f/call.txt"}})
    assert body["text"].splitlines() == [
        "✅ *call* is ready (2 min 30 s)", "Source: call.mp4", "We agreed on the budget.",
        "<http://h/edit/call|Open in the editor>", "Files: <http://h/f/call.txt|call.txt>, call.srt"]
    assert body["audiobaked"]["status"] == "done" and body["audiobaked"]["seconds"] == 150
    failed = notify.payload("call", "failed", error="CUDA out of memory", seconds=4)
    assert failed["text"] == "❌ *call* failed (4 s)\nError: CUDA out of memory"
    assert notify.payload("x", "cancelled")["text"] == "⏹️ *x* was cancelled"


def test_analysis_summary(tmp_path):
    (tmp_path / "call_analysis.md").write_text(
        "# Call\n\n## Summary\n\nWe agreed on the budget.\nAna owns it.\n\nSecond paragraph.\n\n## Decisions\n- x\n")
    assert notify.analysis_summary(str(tmp_path), "call") == "We agreed on the budget.\nAna owns it."
    (tmp_path / "long_analysis.md").write_text("word " * 300)
    text = notify.analysis_summary(str(tmp_path), "long")
    assert len(text) <= notify.SUMMARY_CHARS + 1 and text.endswith("…")
    assert notify.analysis_summary(str(tmp_path), "missing") is None


def test_send(hook):
    assert notify.send(hook.url, {"text": "hi"}) is None
    assert hook.got == [("application/json", {"text": "hi"})]
    hook.handler.status = 404
    assert notify.send(hook.url, {"text": "hi"}) == "HTTP 404"
    assert notify.send("http://127.0.0.1:9/nothing", {}, timeout=2)  # refused: an error, not an exception
    messages = []
    notify.send_later(hook.url, {"text": "x"}, report=messages.append).join(5)
    assert messages == ["Webhook failed: HTTP 404"]


def test_main_notified(tmp_path, hook):
    from audiobaked import main
    out = tmp_path / "call"
    out.mkdir()
    (out / "call.txt").write_text("x")
    (out / ".hidden").write_text("x")
    args = SimpleNamespace(notify=hook.url)
    assert main.notified(lambda: str(out), "in/call.mp4", args) == str(out)
    body = hook.got[-1][1]
    assert body["audiobaked"]["recording"] == "call" and body["audiobaked"]["files"] == ["call.txt"]

    def boom():
        raise RuntimeError("no audio stream")
    with pytest.raises(RuntimeError):
        main.notified(boom, "https://youtu.be/abc", args)
    assert hook.got[-1][1]["audiobaked"]["status"] == "failed"
    assert hook.got[-1][1]["audiobaked"]["recording"] == "https://youtu.be/abc"
    count = len(hook.got)
    assert main.notified(lambda: "d", "x", SimpleNamespace(notify=None)) == "d" and len(hook.got) == count
