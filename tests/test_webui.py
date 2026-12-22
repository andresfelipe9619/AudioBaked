"""webui.py routes, with the transcription pipeline replaced by a fake."""
import io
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
    with webui._jobs_lock:
        webui._jobs.clear()
    return webui.app.test_client(), seen


def wait_for(client, job_id, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = client.get(f"/api/jobs/{job_id}").get_json()
        if job["status"] in ("done", "failed"):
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
        "chapters": "1", "clips": "2", "clip_vertical": "1",
    }, content_type="multipart/form-data")
    assert r.status_code == 201
    job = wait_for(client, r.get_json()[0]["id"])
    assert job["status"] == "done" and job["files"] == ["clip.srt", "clip.txt", "clip_clips/clip_01_hook.mp4"]

    _, name, args = seen[0]
    assert name == "clip.mp3"
    assert (args["model"], args["language"], args["num_speakers"], args["speaker_names"], args["preset"]) == (
        "small", "es", 2, "Ana, Luis", "meeting")
    assert args["action_items"] is True and args["karaoke"] is True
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
