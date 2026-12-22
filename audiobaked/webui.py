"""AudioBaked web UI: drag-and-drop transcription in the browser.

Run:
    python webui.py                      # http://127.0.0.1:7860
    python webui.py --port 8000 --output-dir ./exports

Drop audio/video files (or paste URLs), pick options, and the files are run
through the same pipeline as main.py. Jobs run one at a time in a background
worker (models are heavy); the page polls for status and lists the outputs.
Uploaded files are stored in a temp folder and deleted after processing.

The server binds to 127.0.0.1 by default. It has no authentication, so only
use --host 0.0.0.0 on a network you trust.
"""
import argparse
import os
import queue
import shutil
import tempfile
import threading
import time
import traceback
import uuid
from types import SimpleNamespace

from dotenv import load_dotenv
from flask import Flask, abort, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from audiobaked import analysis
from audiobaked import ask as ask_lib
from audiobaked import subtitles
from audiobaked import translate
from audiobaked import speakers
load_dotenv()  # before the first page load, so the page sees OPENAI_API_KEY etc.

MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
AUDIO_SUFFIXES = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma")
PREVIEW_SUFFIXES = (".txt", ".md", ".srt", ".vtt", ".json", ".csv")
PREVIEW_MAX_CHARS = 200_000

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("AUDIOBAKED_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
app.config["OUTPUT_DIR"] = os.path.abspath("output")

_jobs = {}
_jobs_lock = threading.Lock()
_queue = queue.Queue()
_worker_started = False
_pipeline = None  # main.py, imported lazily so the page loads before torch/whisperx


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from audiobaked import main
        _pipeline = main
    return _pipeline


def _set(job_id, **fields):
    with _jobs_lock:
        _jobs[job_id].update(fields)


def _public(job):
    return {k: v for k, v in job.items() if not k.startswith("_")}


def build_args(options, output_dir):
    """The argparse-like namespace main.process_file / process_url expect."""
    analyze = options.get("analyze", False)
    burn = options.get("burn", False)
    return SimpleNamespace(
        model=options.get("model") or "medium",
        language=options.get("language") or None,
        num_speakers=options.get("num_speakers"),
        speaker_names=options.get("speaker_names"),
        preset=options.get("preset"),
        action_items=options.get("action_items", False),
        force=options.get("force", False),
        initial_prompt=options.get("initial_prompt"),
        karaoke=options.get("karaoke", False),
        subtitle_style=options.get("subtitle_style"),
        translate=options.get("translate"),
        chapters=options.get("chapters", False),
        clips=options.get("clips", 0),
        clip_vertical=options.get("clip_vertical", False),
        clean_audio="light" if options.get("clean_audio") else None,
        guess_speaker_names=options.get("guess_speaker_names", False),
        output_dir=output_dir,
        extract_audio=False,
        burn=burn,
        export_only=not burn,
        analyze=analyze,
        cookies_from_browser=os.getenv("AUDIOBAKED_COOKIES_FROM_BROWSER"),
        cookies=None,
        keep_media=None,
    )


def run_job(job_id):
    with _jobs_lock:
        job = _jobs[job_id]
        source, kind, options, upload_dir = job["source"], job["kind"], job["_options"], job.get("_upload_dir")
    _set(job_id, status="running", started_at=time.time())
    try:
        pipeline = get_pipeline()
        args = build_args(options, app.config["OUTPUT_DIR"])
        if kind == "url":
            execution_dir = pipeline.process_url(source, args)
        else:
            if job["_path"].lower().endswith(AUDIO_SUFFIXES):
                args.burn, args.export_only = False, True  # nothing to burn into
                with _jobs_lock:
                    _jobs[job_id]["options"]["burn"] = False
            execution_dir = pipeline.process_file(job["_path"], args)
        _set(job_id, status="done", _dir=execution_dir, files=list_outputs(execution_dir))
    except Exception as e:  # report the failure in the UI, keep the worker alive
        traceback.print_exc()
        _set(job_id, status="failed", error=str(e) or e.__class__.__name__)
    finally:
        _set(job_id, finished_at=time.time())
        if upload_dir:
            shutil.rmtree(upload_dir, ignore_errors=True)


def _worker():
    while True:
        job_id = _queue.get()
        try:
            run_job(job_id)
        finally:
            _queue.task_done()


def ensure_worker():
    global _worker_started
    with _jobs_lock:
        if _worker_started:
            return
        _worker_started = True
    threading.Thread(target=_worker, name="audiobaked-worker", daemon=True).start()


def _new_job(kind, source, options, **private):
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "kind": kind,
        "source": source,
        "status": "queued",
        "options": dict(options),
        "created_at": time.time(),
        "files": [],
        "error": None,
        "_options": options,
        **private,
    }
    with _jobs_lock:
        _jobs[job_id] = job
    _queue.put(job_id)
    return job


def _parse_options(form):
    model = form.get("model", "medium")
    if model not in MODELS:
        abort(400, f"Unknown model: {model}")
    language = (form.get("language") or "").strip().lower()
    if language and not (language.isalpha() and 2 <= len(language) <= 3):
        abort(400, f"Invalid language code: {language}")
    num_speakers = (form.get("num_speakers") or "").strip()
    if num_speakers and not (num_speakers.isdigit() and 1 <= int(num_speakers) <= 20):
        abort(400, f"Speakers must be a number from 1 to 20, not {num_speakers!r}")
    speaker_names = (form.get("speaker_names") or "").strip()[:500]
    try:
        speakers.parse_names(speaker_names, [])  # format check only
    except ValueError as e:
        abort(400, str(e))
    preset = (form.get("preset") or "").strip() or None
    if preset and preset not in analysis.list_presets():
        abort(400, f"Unknown preset: {preset}")
    subtitle_style = (form.get("subtitle_style") or "").strip() or None
    if subtitle_style and subtitle_style not in subtitles.STYLES:
        abort(400, f"Unknown subtitle style: {subtitle_style}")
    try:
        langs = translate.parse_languages((form.get("translate") or "")[:100])
    except ValueError as e:
        abort(400, str(e))
    clips = (form.get("clips") or "").strip()
    if clips and not (clips.isdigit() and 0 <= int(clips) <= 10):
        abort(400, f"Clips must be a number from 0 to 10, not {clips!r}")
    truthy = ("1", "true", "on", "yes")
    return {
        "subtitle_style": subtitle_style,
        "translate": ",".join(langs) or None,
        "chapters": form.get("chapters", "").lower() in truthy,
        "clips": int(clips) if clips else 0,
        "clip_vertical": form.get("clip_vertical", "").lower() in truthy,
        "clean_audio": form.get("clean_audio", "").lower() in truthy,
        "preset": preset,
        "speaker_names": speaker_names or None,
        "guess_speaker_names": form.get("guess_speaker_names", "").lower() in truthy,
        "action_items": form.get("action_items", "").lower() in truthy,
        "force": form.get("force", "").lower() in truthy,
        "karaoke": form.get("karaoke", "").lower() in truthy,
        "initial_prompt": (form.get("initial_prompt") or "").strip()[:1000] or None,
        "model": model,
        "language": language or None,
        "num_speakers": int(num_speakers) if num_speakers else None,
        "analyze": form.get("analyze", "").lower() in truthy,
        "burn": form.get("burn", "").lower() in truthy,
    }


@app.get("/")
def index():
    return render_template(
        "index.html",
        models=MODELS,
        default_language=os.getenv("AUDIOBAKED_LANGUAGE", ""),
        has_openai=bool(os.getenv("OPENAI_API_KEY")),
        analysis_model=analysis.default_model(),
        presets=analysis.list_presets(),
        styles=list(subtitles.STYLES),
        default_preset=None if os.getenv("OPENAI_SYSTEM_PROMPT") else (os.getenv("AUDIOBAKED_PRESET") or analysis.DEFAULT_PRESET),
        has_hf=bool(os.getenv("HF_TOKEN")),
    )


@app.post("/api/ask")
def ask_recordings():
    """Search (and, with OPENAI_API_KEY, answer) across every transcript in the output folder."""
    data = request.get_json(silent=True) or request.form
    question = str(data.get("question") or "").strip()[:500]
    if not question:
        abort(400, "Type a question.")
    client = None
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    try:
        result = ask_lib.ask(question, app.config["OUTPUT_DIR"], client, analysis.default_model())
    except Exception as e:  # the AI provider failed: still show the passages
        traceback.print_exc()
        result = ask_lib.ask(question, app.config["OUTPUT_DIR"])
        result["error"] = str(e)
    result["sources"] = [{"label": ask_lib.label(p), "title": p.get("title"), "text": p["text"]}
                         for p in result["sources"]]
    return jsonify(result)


@app.post("/api/jobs")
def create_jobs():
    options = _parse_options(request.form)
    urls = [u.strip() for u in request.form.get("urls", "").splitlines() if u.strip() and not u.strip().startswith("#")]
    uploads = [f for f in request.files.getlist("files") if f and f.filename]
    if not urls and not uploads:
        abort(400, "Add at least one file or URL.")
    bad = [u for u in urls if not u.lower().startswith(("http://", "https://"))]
    if bad:
        abort(400, f"Not a URL: {bad[0]}")

    ensure_worker()
    created = []
    for upload in uploads:
        name = secure_filename(upload.filename) or "upload"
        upload_dir = tempfile.mkdtemp(prefix="audiobaked_upload_")
        path = os.path.join(upload_dir, name)
        upload.save(path)
        created.append(_new_job("file", upload.filename, options, _path=path, _upload_dir=upload_dir))
    for url in urls:
        created.append(_new_job("url", url, options))
    return jsonify([_public(j) for j in created]), 201


@app.get("/api/jobs")
def list_jobs():
    with _jobs_lock:
        jobs = sorted(_jobs.values(), key=lambda j: j["created_at"], reverse=True)
        return jsonify([_public(j) for j in jobs])


def _get_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        return dict(job)


@app.get("/api/jobs/<job_id>")
def get_job(job_id):
    return jsonify(_public(_get_job(job_id)))


def list_outputs(directory):
    """Output files, plus those one folder down (e.g. <name>_clips/clip_01.mp4), as relative paths."""
    files = []
    for name in sorted(os.listdir(directory)):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            files.append(name)
        elif os.path.isdir(path):
            files += [f"{name}/{sub}" for sub in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, sub))]
    return files


def _job_file(job_id, name):
    job = _get_job(job_id)
    if job["status"] != "done" or name not in job["files"]:
        abort(404)
    return job["_dir"], name


@app.get("/api/jobs/<job_id>/files/<path:name>")
def download_file(job_id, name):
    directory, name = _job_file(job_id, name)
    return send_from_directory(directory, name, as_attachment=request.args.get("download") == "1")


@app.get("/api/jobs/<job_id>/preview/<path:name>")
def preview_file(job_id, name):
    directory, name = _job_file(job_id, name)
    if not name.lower().endswith(PREVIEW_SUFFIXES):
        abort(400, "No preview for this file type.")
    with open(os.path.join(directory, name), encoding="utf-8", errors="replace") as f:
        text = f.read(PREVIEW_MAX_CHARS + 1)
    truncated = len(text) > PREVIEW_MAX_CHARS
    return jsonify({"name": name, "text": text[:PREVIEW_MAX_CHARS], "truncated": truncated})


@app.errorhandler(400)
@app.errorhandler(404)
@app.errorhandler(413)
def json_error(e):
    return jsonify({"error": e.description}), e.code


def main():
    parser = argparse.ArgumentParser(description="🍃 AudioBaked web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--output-dir", default="output", help="Directory for output files")
    args = parser.parse_args()

    app.config["OUTPUT_DIR"] = os.path.abspath(args.output_dir)
    os.makedirs(app.config["OUTPUT_DIR"], exist_ok=True)
    ensure_worker()
    print(f"🍃 AudioBaked web UI on http://{args.host}:{args.port}  (outputs: {app.config['OUTPUT_DIR']})")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
