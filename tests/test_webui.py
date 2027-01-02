"""webui.py routes, with the transcription pipeline replaced by a fake."""
import io
import json
import os
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("flask")

from audiobaked import webui  # noqa: E402


@pytest.fixture
def app(tmp_path, monkeypatch):
    seen = []

    def process_file(path, args):
        seen.append(("file", os.path.basename(path), vars(args).copy()))
        out = tmp_path / "out" / "clip"
        out.mkdir(parents=True, exist_ok=True)
        (out / "clip.txt").write_text("SPEAKER_00: <b>hola</b>\n", encoding="utf-8")
        (out / "clip.srt").write_text("1\n", encoding="utf-8")
        (out / "clip_clips").mkdir(exist_ok=True)
        (out / "clip_clips" / "clip_01_hook.mp4").write_bytes(b"video")
        return str(out)

    def process_url(url, args):
        raise RuntimeError("login required")

    monkeypatch.setattr(webui, "_pipeline", SimpleNamespace(process_file=process_file, process_url=process_url))
    monkeypatch.setitem(webui.app.config, "OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setitem(webui.app.config, "TOKEN", None)  # even if AUDIOBAKED_TOKEN is set here
    monkeypatch.setitem(webui.app.config, "WEBHOOK", None)
    with webui._jobs_lock:
        webui._jobs.clear()
    return webui.app.test_client(), seen


def wait_for(client, job_id, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").get_json()
        if job["status"] in webui.FINISHED:
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_index_renders(app):
    client, _ = app
    html = client.get("/").get_data(as_text=True)
    assert 'id="drop"' in html and 'name="preset"' in html


def test_upload_runs_pipeline_and_serves_outputs(app):
    client, seen = app
    r = client.post("/api/jobs", data={
        "files": (io.BytesIO(b"fake audio"), "clip.mp3"),
        "model": "small", "language": "es", "num_speakers": "2", "speaker_names": "Ana, Luis",
        "analyze": "1", "burn": "1", "preset": "meeting", "action_items": "1", "karaoke": "1", "subtitle_style": "vertical", "translate": "en, pt-BR",
        "chapters": "1", "minutes": "1", "audiogram": "all", "audiogram_shape": "vertical", "clips": "2", "clip_vertical": "1",
    }, content_type="multipart/form-data")
    assert r.status_code == 201
    job = wait_for(client, r.get_json()[0]["id"])
    assert job["status"] == "done" and job["files"] == ["clip.srt", "clip.txt", "clip_clips/clip_01_hook.mp4"]

    _, name, args = seen[0]
    assert name == "clip.mp3"
    assert (args["model"], args["language"], args["num_speakers"], args["speaker_names"], args["preset"]) == (
        "small", "es", 2, "Ana, Luis", "meeting")
    assert args["action_items"] is True and args["karaoke"] is True
    assert args["minutes"] is True and (args["audiogram"], args["audiogram_shape"]) == ("all", "vertical")
    assert (args["subtitle_style"], args["translate"], args["chapters"], args["clips"], args["clip_vertical"]) == (
        "vertical", "en,pt-BR", True, 2, True)
    assert args["burn"] is False and args["export_only"] is True  # audio upload: nothing to burn
    assert job["options"]["burn"] is False

    preview = client.get(f"/api/jobs/{job['id']}/preview/clip.txt").get_json()
    assert preview["text"] == "SPEAKER_00: <b>hola</b>\n"
    download = client.get(f"/api/jobs/{job['id']}/files/clip.srt?download=1")
    assert download.status_code == 200 and "attachment" in download.headers["Content-Disposition"]
    clip = client.get(f"/api/jobs/{job['id']}/files/clip_clips%2Fclip_01_hook.mp4")
    assert clip.status_code == 200 and clip.data == b"video"


def test_failed_url_reports_error(app):
    client, _ = app
    r = client.post("/api/jobs", data={"urls": "https://www.instagram.com/reel/x/\n# comment"})
    jobs = r.get_json()
    assert len(jobs) == 1
    job = wait_for(client, jobs[0]["id"])
    assert job["status"] == "failed" and job["error"] == "login required"


@pytest.mark.parametrize("form, message", [
    ({}, "Add at least one file or URL"),
    ({"urls": "notaurl"}, "Not a URL"),
    ({"urls": "https://a.b", "model": "huge"}, "Unknown model"),
    ({"urls": "https://a.b", "language": "e1"}, "Invalid language"),
    ({"urls": "https://a.b", "num_speakers": "40"}, "Speakers must be"),
    ({"urls": "https://a.b", "speaker_names": "SPEAKER_00=Ana,Luis"}, "SPEAKER_NN=Name"),
    ({"urls": "https://a.b", "preset": "../secret"}, "Unknown preset"),
    ({"urls": "https://a.b", "subtitle_style": "neon"}, "Unknown subtitle style"),
    ({"urls": "https://a.b", "translate": "english"}, "Not a language code"),
    ({"urls": "https://a.b", "clips": "99"}, "Clips must be"),
])
def test_bad_input_is_rejected(app, form, message):
    client, _ = app
    r = client.post("/api/jobs", data=form)
    assert r.status_code == 400 and message in r.get_json()["error"]


def test_files_outside_a_finished_job_are_not_served(app):
    client, _ = app
    assert client.get("/api/jobs/nope/files/x.txt").status_code == 404
    r = client.post("/api/jobs", data={"files": (io.BytesIO(b"a"), "clip.mp3")}, content_type="multipart/form-data")
    job = wait_for(client, r.get_json()[0]["id"])
    for name in ("../../etc/passwd", "..%2F..%2Fetc%2Fpasswd", "other.txt"):
        assert client.get(f"/api/jobs/{job['id']}/files/{name}").status_code == 404


def test_ask_endpoint(app, tmp_path, monkeypatch):
    client, _ = app
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    out = tmp_path / "out" / "call"
    out.mkdir(parents=True)
    (out / "call.txt").write_text("SPEAKER_00: the budget is ten thousand\n", encoding="utf-8")
    r = client.post("/api/ask", json={"question": "budget?"})
    data = r.get_json()
    assert r.status_code == 200 and data["answer"] is None and data["recordings"] == 1
    assert data["sources"][0]["label"] == "call" and "ten thousand" in data["sources"][0]["text"]
    assert client.post("/api/ask", json={"question": "  "}).status_code == 400


def test_live_log_and_persistence(app, tmp_path, monkeypatch):
    client, _ = app
    from audiobaked import main as real_main

    def process_file(path, args):
        webui.get_pipeline().console.print("🎤 Transcribing step one")
        out = tmp_path / "out" / "clip"
        out.mkdir(parents=True, exist_ok=True)
        (out / "clip.txt").write_text("SPEAKER_00: hola\n", encoding="utf-8")
        (out / "clip_segments.json").write_text('[{"start": 0, "end": 1, "text": "hola", "speaker": "SPEAKER_00"}]')
        return str(out)

    class Console:  # stands in for rich's, which may be stubbed out in this environment
        def __init__(self, file, **kwargs):
            self.file = file

        def print(self, *parts, **kwargs):
            self.file.write(" ".join(map(str, parts)) + "\n")

    monkeypatch.setattr(webui, "Console", Console)
    pipeline = SimpleNamespace(process_file=process_file, process_url=None, console=real_main.console)
    monkeypatch.setattr(webui, "_pipeline", pipeline)
    r = client.post("/api/jobs", data={"files": (io.BytesIO(b"x"), "clip.mp3")}, content_type="multipart/form-data")
    job = wait_for(client, r.get_json()[0]["id"])
    assert job["status"] == "done" and job["recording"] == "clip"
    assert "🎤 Transcribing step one" in job["log"]
    assert pipeline.console is real_main.console  # restored

    saved = json.loads((tmp_path / "out" / webui.JOBS_FILE).read_text())
    assert saved[0]["id"] == job["id"] and saved[0]["_dir"].endswith("clip") and "_path" not in saved[0]

    # A restart restores the list; jobs that were still running come back as interrupted.
    saved.append(dict(saved[0], id="stale", status="running", files=[]))
    (tmp_path / "out" / webui.JOBS_FILE).write_text(json.dumps(saved))
    with webui._jobs_lock:
        webui._jobs.clear()
    assert webui.load_jobs(str(tmp_path / "out")) == 2
    jobs = {j["id"]: j for j in client.get("/api/jobs").get_json()}
    assert jobs[job["id"]]["files"] == ["clip.txt", "clip_segments.json"]
    assert jobs["stale"]["status"] == "interrupted" and "Add it again" in jobs["stale"]["error"]
    assert client.get(f"/api/jobs/{job['id']}/files/clip.txt").status_code == 200

    assert client.delete("/api/jobs/stale").status_code == 204
    assert client.delete("/api/jobs/stale").status_code == 404
    assert "stale" not in [j["id"] for j in json.loads((tmp_path / "out" / webui.JOBS_FILE).read_text())]


def test_remove_only_finished(app):
    client, _ = app
    with webui._jobs_lock:
        webui._jobs["q"] = {"id": "q", "status": "queued", "created_at": 0}
    assert client.delete("/api/jobs/q").status_code == 400


def test_editor_routes(app, tmp_path):
    client, _ = app
    d = tmp_path / "out" / "call"
    d.mkdir(parents=True)
    (d / "call_segments.json").write_text(json.dumps([
        {"start": 0, "end": 2, "text": "hola", "speaker": "SPEAKER_00", "words": []},
        {"start": 2, "end": 4, "text": "chao", "speaker": "SPEAKER_01", "words": []}]))
    (d / "call_listen.m4a").write_bytes(b"0123456789")

    assert "call" in client.get("/edit").get_data(as_text=True)
    assert 'const NAME = "call"' in client.get("/edit/call").get_data(as_text=True)
    assert client.get("/edit/nope").status_code == 404
    assert client.get("/api/recordings/..%2Fcall/transcript").status_code == 404

    data = client.get("/api/recordings/call/transcript").get_json()
    assert data["labels"] == ["SPEAKER_00", "SPEAKER_01"] and data["audio"] == "call_listen.m4a"
    audio = client.get("/api/recordings/call/audio", headers={"Range": "bytes=2-5"})
    assert audio.status_code == 206 and audio.data == b"2345"

    r = client.post("/api/recordings/call/transcript", json={
        "segments": [{"text": "hola!", "speaker": "SPEAKER_00"}, {"text": "chao", "speaker": "SPEAKER_01"}],
        "names": {"SPEAKER_00": "Ana"}})
    assert r.status_code == 200 and "call.srt" in r.get_json()["saved"]
    assert (d / "call.txt").read_text(encoding="utf-8") == "Ana: hola!\nSPEAKER_01: chao\n"
    bad = client.post("/api/recordings/call/transcript", json={"segments": [], "names": {}})
    assert bad.status_code == 400 and "Reload" in bad.get_json()["error"]
    assert client.post("/api/recordings/call/transcript", data="x").status_code == 400


def test_job_log_with_rich(monkeypatch):
    rich = pytest.importorskip("rich.console")
    if not hasattr(rich.Console, "export_text"):
        pytest.skip("rich is stubbed here")
    with webui._jobs_lock:
        webui._jobs["r"] = {"id": "r", "log": []}
    module = SimpleNamespace(console=rich.Console())
    with webui.capture_log("r", [module]):
        module.console.print("[bold]🎤 Transcribing[/bold] with a long line " + "x" * 150)
        module.console.rule("2/3 call.mp4")
    log = webui._jobs["r"]["log"]
    assert log[0].startswith("🎤 Transcribing with a long line xxx") and "[bold]" not in log[0]
    assert "2/3 call.mp4" in log[-1]


def test_cancel_queued_and_running_jobs(app, monkeypatch):
    client, _ = app
    import threading
    started, release = threading.Event(), threading.Event()
    seen = []

    def process_file(path, args):
        webui.get_pipeline().console.print("step one")
        started.set()
        release.wait(5)
        try:
            webui.get_pipeline().console.print("step two")  # the cancel takes effect here
        except Exception:  # pipeline-style handler: must not swallow the cancel
            seen.append("swallowed")
        seen.append("kept going")
        return "/nowhere"

    class Console:
        def __init__(self, file, **kwargs):
            self.file = file

        def print(self, *parts, **kwargs):
            self.file.write(" ".join(map(str, parts)) + "\n")

    monkeypatch.setattr(webui, "Console", Console)
    monkeypatch.setattr(webui, "_pipeline", SimpleNamespace(process_file=process_file, process_url=None,
                                                             console=None))
    first = client.post("/api/jobs", data={"files": (io.BytesIO(b"x"), "a.mp3")},
                        content_type="multipart/form-data").get_json()[0]
    second = client.post("/api/jobs", data={"files": (io.BytesIO(b"x"), "b.mp3")},
                         content_type="multipart/form-data").get_json()[0]
    assert started.wait(5)

    r = client.post(f"/api/jobs/{second['id']}/cancel")
    assert r.status_code == 200 and r.get_json()["status"] == "cancelled"
    assert not os.path.exists(webui._jobs[second["id"]]["_upload_dir"])

    r = client.post(f"/api/jobs/{first['id']}/cancel")
    assert r.get_json()["status"] == "running" and r.get_json()["cancel_requested"]
    release.set()
    job = wait_for(client, first["id"])
    assert job["status"] == "cancelled" and job["log"][-1] == "Cancelled." and seen == []
    assert client.post(f"/api/jobs/{first['id']}/cancel").status_code == 400
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    assert client.delete(f"/api/jobs/{second['id']}").status_code == 204


def test_progress_stages(app, monkeypatch):
    client, _ = app
    monkeypatch.setenv("HF_TOKEN", "x")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    assert webui.planned_stages("url", {"analyze": True, "burn": True}) == [
        "download", "transcribe", "align", "speakers", "ai", "video"]
    monkeypatch.delenv("HF_TOKEN")
    assert webui.planned_stages("file", {"analyze": True}) == ["transcribe", "align", "ai"]
    monkeypatch.delenv("OPENAI_API_KEY")
    assert webui.planned_stages("file", {"analyze": True, "clips": 2}) == ["transcribe", "align", "video"]
    assert webui.stage_of("   🎬 00:10–00:40 Hook") == "video"
    assert webui.stage_of("🗣️ Speaker hints: 2") is None and webui.stage_of("hola") is None

    with webui._jobs_lock:
        webui._jobs["p"] = {"id": "p", "log": [], "stages": ["transcribe", "align"], "stage": None}
    webui._append_log("p", ["🎤 Transcribing with WhisperX", "🔥 Burning"])  # video isn't planned: ignored
    assert webui._jobs["p"]["stage"] == "transcribe"
    webui._append_log("p", ["🧭 Aligning word timings..."])
    assert webui._jobs["p"]["stage"] == "align"
    assert '"align": "Align"' in client.get("/").get_data(as_text=True)


def test_editor_fixes_route(app, tmp_path, monkeypatch):
    client, _ = app
    d = tmp_path / "out" / "call"
    d.mkdir(parents=True)
    (d / "call_segments.json").write_text("[]")
    monkeypatch.setenv("AUDIOBAKED_FIXES_FILE", str(tmp_path / "fixes.json"))
    r = client.post("/api/recordings/call/fixes", json={"find": "Juan", "replace": "Joan"})
    assert r.status_code == 200 and r.get_json() == {"added": True, "file": "fixes.json"}
    assert json.loads((tmp_path / "fixes.json").read_text())[0]["why"] == "editor: call"
    assert client.post("/api/recordings/call/fixes", json={"find": ""}).status_code == 400
    assert client.post("/api/recordings/nope/fixes", json={"find": "a"}).status_code == 404


def test_token_required(app, monkeypatch):
    client, _ = app
    monkeypatch.setitem(webui.app.config, "TOKEN", "s3cret-token-xyz")
    monkeypatch.setattr(webui.time, "sleep", lambda s: None)

    r = client.get("/edit/call?x=1")
    assert r.status_code == 302 and r.headers["Location"].endswith("/login?next=%2Fedit%2Fcall%3Fx%3D1")
    r = client.get("/api/jobs")
    assert r.status_code == 401 and "Log in" in r.get_json()["error"]
    assert client.post("/api/jobs", data={"urls": "https://a.b"}).status_code == 401
    assert "Access token" in client.get("/login").get_data(as_text=True)

    r = client.post("/login", data={"token": "wrong", "next": "/edit"})
    assert r.status_code == 401 and "not the token" in r.get_data(as_text=True)
    assert client.get("/api/jobs").status_code == 401

    # API clients: a Bearer header.
    assert client.get("/api/jobs", headers={"Authorization": "Bearer s3cret-token-xyz"}).status_code == 200
    assert client.get("/api/jobs", headers={"Authorization": "Bearer s3cret"}).status_code == 401

    # Browsers: log in once, then the cookie (which doesn't contain the token) does it.
    r = client.post("/login", data={"token": "s3cret-token-xyz", "next": "//evil.example/x"})
    assert r.status_code == 302 and r.headers["Location"] == "/"
    cookie = r.headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "s3cret-token-xyz" not in cookie
    assert client.get("/api/jobs").status_code == 200
    assert "Log out" in client.get("/").get_data(as_text=True)

    client.post("/logout")
    assert client.get("/api/jobs").status_code == 401


def test_no_token_means_open(app, monkeypatch):
    client, _ = app
    monkeypatch.setitem(webui.app.config, "TOKEN", None)
    assert client.get("/api/jobs").status_code == 200
    assert "Log out" not in client.get("/").get_data(as_text=True)
    assert client.get("/login?next=/edit").headers["Location"] == "/edit"


def test_safe_next():
    for bad in ("//evil.example", "https://evil.example", "/\\evil", "", None):
        assert webui._safe_next(bad) == "/"
    assert webui._safe_next("/edit/call?x=1") == "/edit/call?x=1"


def test_ask_one_recording(app, tmp_path, monkeypatch):
    client, _ = app
    from audiobaked import ask as ask_lib
    d = tmp_path / "out" / "call"
    d.mkdir(parents=True)
    (d / "call.txt").write_text("x", encoding="utf-8")
    (d / "call_segments.json").write_text(json.dumps([
        {"start": 0, "end": 5, "text": "hola " * 200, "speaker": "SPEAKER_00"},
        {"start": 65, "end": 70, "text": "el presupuesto es diez mil", "speaker": "SPEAKER_01"}]))
    seen = {}

    def fake_ask(question, output_dir, client=None, model=None, recording=None, **kw):
        seen["recording"] = recording
        items = ask_lib.passages([r for r in ask_lib.find_recordings(output_dir) if r["name"] == recording])
        return {"answer": "Diez mil [2].", "sources": items, "terms": [], "recordings": 1, "whole": True}

    monkeypatch.setattr(ask_lib, "ask", fake_ask)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    import sys
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda api_key: object()))
    r = client.post("/api/ask", json={"question": "presupuesto?", "recording": "call"})
    data = r.get_json()
    assert r.status_code == 200 and seen["recording"] == "call"
    assert [(s["n"], s["time"], s["recording"]) for s in data["sources"]] == [(2, 65.0, "call")]  # only what's cited
    assert client.post("/api/ask", json={"question": "x", "recording": "../etc"}).status_code == 404
    assert 'Ask this recording' in client.get("/edit/call").get_data(as_text=True)


def test_webhook_when_job_finishes(app, monkeypatch):
    client, _ = app
    from audiobaked import notify
    sent = []
    monkeypatch.setattr(notify, "send_later", lambda url, body, report=print: sent.append((url, body)))
    monkeypatch.setitem(webui.app.config, "WEBHOOK", "https://hooks.example/x")
    monkeypatch.setenv(notify.PUBLIC_URL_ENV, "https://audio.example.com/")
    r = client.post("/api/jobs", data={"files": (io.BytesIO(b"fake"), "clip.mp4")}, content_type="multipart/form-data")
    wait_for(client, r.get_json()[0]["id"])
    r = client.post("/api/jobs", data={"urls": "https://www.instagram.com/reel/x/"})
    wait_for(client, r.get_json()[0]["id"])
    deadline = time.time() + 2
    while len(sent) < 2 and time.time() < deadline:  # notify runs just after the status is set
        time.sleep(0.02)
    done, failed = sent[0][1]["audiobaked"], sent[1][1]["audiobaked"]
    assert sent[0][0] == "https://hooks.example/x"
    assert done["status"] == "done" and done["recording"] == "clip" and "clip.txt" in done["files"]
    assert done["file_urls"]["clip.txt"].startswith("https://audio.example.com/api/jobs/")
    assert failed["status"] == "failed" and failed["error"] == "login required" and not failed["editor_url"]


def test_bad_audiogram_options(app):
    client, _ = app
    for form in ({"audiogram": "12:00-13:00"}, {"audiogram": "all", "audiogram_shape": "round"}):
        r = client.post("/api/jobs", data={"urls": "https://youtu.be/x", **form})
        assert r.status_code == 400
