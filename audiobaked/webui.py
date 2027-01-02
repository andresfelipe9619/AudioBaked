"""AudioBaked web UI: drag-and-drop transcription in the browser.

Run:
    python webui.py                      # http://127.0.0.1:7860
    python webui.py --port 8000 --output-dir ./exports

Drop audio/video files (or paste URLs), pick options, and the files are run
through the same pipeline as main.py. Jobs run one at a time in a background
worker (models are heavy); the page polls for status, shows each job's log
as it runs, and lists the outputs. Uploaded files are stored in a temp folder
and deleted after processing. The job list is saved in the output folder
(.audiobaked-jobs.json), so it survives a restart. /edit opens the transcript
editor. A queued job can be cancelled at once; a running one stops at its next
step (the step in progress, such as transcription, finishes first).

The server binds to 127.0.0.1 by default. To share it, set a token
(AUDIOBAKED_TOKEN or --token): the page then asks for it once and keeps it in
a cookie, and API clients send it as "Authorization: Bearer <token>". Without
a token there is no login, so only use --host 0.0.0.0 on a network you trust.
"""
import argparse
import contextlib
import hashlib
import hmac
import json
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse
import uuid
from types import SimpleNamespace

from dotenv import load_dotenv
from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory
from werkzeug.utils import secure_filename
from rich.console import Console

from audiobaked import analysis
from audiobaked import clean_transcripts
from audiobaked import editor
from audiobaked import notify
from audiobaked import ask as ask_lib
from audiobaked import subtitles
from audiobaked import translate
from audiobaked import speakers
load_dotenv()  # before the first page load, so the page sees OPENAI_API_KEY etc.

MODELS = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
AUDIO_SUFFIXES = (".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma")
PREVIEW_SUFFIXES = (".txt", ".md", ".srt", ".vtt", ".json", ".csv")
PREVIEW_MAX_CHARS = 200_000
JOBS_FILE = ".audiobaked-jobs.json"
LOG_LINES = 300  # per job, the most recent
LOG_SAVE_SECONDS = 5
FINISHED = ("done", "failed", "interrupted", "cancelled")
# What is saved of a job; uploads (_path, _upload_dir) are temporary and not kept.
SAVED_KEYS = ("id", "kind", "source", "status", "options", "created_at", "started_at", "finished_at",
              "files", "error", "log", "recording", "stages", "stage", "_dir")

# Steps shown in a job's progress bar, in order, with the start of the log lines that begin them.
STAGES = (
    ("download", "Download", ("⬇️",)),
    ("transcribe", "Transcribe", ("🎤",)),
    ("align", "Align", ("🧭",)),
    ("speakers", "Speakers", ("🗣️ Finding",)),
    ("ai", "AI", ("🏷️ Guessing", "🌍", "📑", "✂️", "🤖", "✅ Extracting action items")),
    ("video", "Video", ("🔥", "🎬")),
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("AUDIOBAKED_MAX_UPLOAD_MB", "2048")) * 1024 * 1024
app.config["OUTPUT_DIR"] = os.path.abspath("output")
app.config["TOKEN"] = os.getenv("AUDIOBAKED_TOKEN") or None
app.config["WEBHOOK"] = None  # set by main() from --notify or AUDIOBAKED_WEBHOOK_URL
TOKEN_COOKIE = "audiobaked_session"
OPEN_PATHS = ("/login",)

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
        _save_jobs()


def _save_jobs():
    """Write the job list to the output folder. Call with _jobs_lock held."""
    path = os.path.join(app.config["OUTPUT_DIR"], JOBS_FILE)
    data = [{k: job.get(k) for k in SAVED_KEYS} for job in _jobs.values()]
    try:
        os.makedirs(app.config["OUTPUT_DIR"], exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
    except OSError as e:  # never fail a job over the list
        print(f"Could not save the job list: {e}", file=sys.stderr)


def load_jobs(output_dir):
    """Restore the job list saved by an earlier run. Jobs it left unfinished are marked interrupted."""
    try:
        with open(os.path.join(output_dir, JOBS_FILE), encoding="utf-8") as f:
            saved = json.load(f)
    except (OSError, ValueError):
        return 0
    with _jobs_lock:
        for job in saved if isinstance(saved, list) else []:
            if not isinstance(job, dict) or not job.get("id"):
                continue
            job = {k: job.get(k) for k in SAVED_KEYS}
            job["log"] = job.get("log") or []
            job["files"] = job.get("files") or []
            if job["status"] not in FINISHED:
                job.update(status="interrupted", error="The server stopped before this job finished. Add it again.")
            if job["status"] == "done":
                if job.get("_dir") and os.path.isdir(job["_dir"]):
                    job["files"] = list_outputs(job["_dir"])  # files may have changed since
                else:
                    job["files"] = []
            _jobs[job["id"]] = job
        _save_jobs()
        return len(_jobs)


_last_log_save = [0.0]


def planned_stages(kind, options):
    """The progress steps a job with these options goes through."""
    ai = (options.get("analyze") or options.get("action_items") or options.get("guess_speaker_names")
          or options.get("translate") or options.get("chapters") or options.get("clips")
          or options.get("audiogram") == "best")
    wanted = {
        "download": kind == "url",
        "transcribe": True,
        "align": True,
        "speakers": bool(os.getenv("HF_TOKEN")),
        "ai": bool(ai) and bool(os.getenv("OPENAI_API_KEY")),
        "video": bool(options.get("burn") or options.get("clips") or options.get("audiogram")),
    }
    return [key for key, _, _ in STAGES if wanted[key]]


def stage_of(line):
    """The progress step a log line starts, if any."""
    text = line.strip()
    for key, _, starts in STAGES:
        if text.startswith(starts):
            return key
    return None


def _append_log(job_id, lines):
    with _jobs_lock:
        job = _jobs[job_id]
        log = job.setdefault("log", [])
        log.extend(lines)
        for line in lines:
            key = stage_of(line)
            if key and key in (job.get("stages") or ()):
                job["stage"] = key
        del log[:-LOG_LINES]
        if time.time() - _last_log_save[0] > LOG_SAVE_SECONDS:  # so a crash keeps most of the log
            _last_log_save[0] = time.time()
            _save_jobs()


class JobCancelled(BaseException):
    """Raised inside a running job when it was cancelled. A BaseException, so the pipeline's
    `except Exception` handlers (which log a warning and carry on) don't swallow it."""


def _cancel_requested(job_id):
    with _jobs_lock:
        return bool(_jobs.get(job_id, {}).get("cancel_requested"))


class JobLog:
    """File-like object for a rich Console: keeps the job's lines, and still prints to the terminal."""

    def __init__(self, job_id):
        self.job_id, self._partial = job_id, ""

    def write(self, text):
        # The pipeline prints at every step, so this is where a cancel takes effect.
        if _cancel_requested(self.job_id):
            raise JobCancelled()
        if sys.__stdout__:
            sys.__stdout__.write(text)
        lines = (self._partial + text).split("\n")
        self._partial = lines.pop()
        lines = [line.rstrip() for line in lines]
        if lines:
            _append_log(self.job_id, lines)
        return len(text)

    def flush(self):
        if sys.__stdout__:
            sys.__stdout__.flush()
        if self._partial:
            _append_log(self.job_id, [self._partial.rstrip()])
            self._partial = ""


@contextlib.contextmanager
def capture_log(job_id, modules):
    """Send the pipeline's console output (main.py, downloader.py) to the job's log while it runs."""
    writer = JobLog(job_id)
    console = Console(file=writer, width=100, no_color=True, highlight=False, soft_wrap=True)
    saved = [(m, m.console) for m in modules if hasattr(m, "console")]
    for module, _ in saved:
        module.console = console
    try:
        yield
    finally:
        writer.flush()
        for module, original in saved:
            module.console = original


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
        minutes=options.get("minutes", False),
        audiogram=options.get("audiogram"),
        audiogram_shape=options.get("audiogram_shape") or "square",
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
        listen_copy=os.getenv("AUDIOBAKED_LISTEN_COPY", "1") != "0",
    )


def run_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job or job["status"] != "queued":  # cancelled or removed while it waited
            return
        source, kind, options, upload_dir = job["source"], job["kind"], job["_options"], job.get("_upload_dir")
        job.update(status="running", started_at=time.time())
        _save_jobs()
    try:
        pipeline = get_pipeline()
        args = build_args(options, app.config["OUTPUT_DIR"])
        from audiobaked import downloader
        with capture_log(job_id, [pipeline, downloader]):
            if kind == "url":
                execution_dir = pipeline.process_url(source, args)
            else:
                if job["_path"].lower().endswith(AUDIO_SUFFIXES):
                    args.burn, args.export_only = False, True  # nothing to burn into
                    with _jobs_lock:
                        _jobs[job_id]["options"]["burn"] = False
                execution_dir = pipeline.process_file(job["_path"], args)
        _set(job_id, status="done", _dir=execution_dir, files=list_outputs(execution_dir),
             recording=os.path.basename(execution_dir) if editor.recording_dir(
                 os.path.dirname(execution_dir), os.path.basename(execution_dir)) else None)
    except JobCancelled:
        _append_log(job_id, ["Cancelled."])
        _set(job_id, status="cancelled", error="Cancelled. Files it had already written stay in the output folder.")
    except Exception as e:  # report the failure in the UI, keep the worker alive
        traceback.print_exc()
        _append_log(job_id, [f"Error: {e}"])
        _set(job_id, status="failed", error=str(e) or e.__class__.__name__)
    finally:
        _set(job_id, finished_at=time.time())
        if upload_dir:
            shutil.rmtree(upload_dir, ignore_errors=True)
        notify_job(job_id)


def notify_job(job_id):
    """POST the finished job to the webhook, if one is set. Links need AUDIOBAKED_PUBLIC_URL."""
    url = app.config.get("WEBHOOK")
    with _jobs_lock:
        job = dict(_jobs.get(job_id) or {})
    if not url or job.get("status") not in ("done", "failed", "cancelled"):
        return None
    execution_dir = job.get("_dir")
    name = os.path.basename(execution_dir) if execution_dir else (job.get("recording") or job.get("source") or job_id)
    base, links = notify.public_url(), {}
    if base:
        if job.get("recording"):
            links["editor"] = f"{base}/edit/{urllib.parse.quote(job['recording'])}"
        links["files"] = {f: f"{base}/api/jobs/{job_id}/files/{urllib.parse.quote(f)}" for f in job.get("files") or []}
    seconds = job["finished_at"] - job["started_at"] if job.get("started_at") and job.get("finished_at") else None
    body = notify.payload(name, job["status"], source=job.get("source"), files=job.get("files") or [],
                          error=job.get("error"), seconds=seconds,
                          summary=notify.analysis_summary(execution_dir, name) if execution_dir else None, links=links)
    def report(msg):
        print(f"{name}: {msg}")
        if job_id in _jobs:
            _append_log(job_id, [msg])
    return notify.send_later(url, body, report=report)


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
        "log": [],
        "recording": None,
        "stages": planned_stages(kind, options),
        "stage": None,
        "_options": options,
        **private,
    }
    with _jobs_lock:
        _jobs[job_id] = job
        _save_jobs()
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
    audiogram = (form.get("audiogram") or "").strip().lower() or None
    if audiogram not in (None, "best", "all"):
        abort(400, "Audiogram must be best or all.")
    shape = (form.get("audiogram_shape") or "square").strip().lower()
    if shape not in ("square", "vertical", "wide"):
        abort(400, f"Unknown audiogram shape: {shape}")
    truthy = ("1", "true", "on", "yes")
    return {
        "audiogram": audiogram,
        "audiogram_shape": shape,
        "subtitle_style": subtitle_style,
        "translate": ",".join(langs) or None,
        "chapters": form.get("chapters", "").lower() in truthy,
        "minutes": form.get("minutes", "").lower() in truthy,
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
        stage_labels={key: label for key, label, _ in STAGES},
        has_token=bool(app.config.get("TOKEN")),
    )


@app.post("/api/ask")
def ask_recordings():
    """Search (and, with OPENAI_API_KEY, answer) across every transcript in the output folder."""
    data = request.get_json(silent=True) or request.form
    question = str(data.get("question") or "").strip()[:500]
    if not question:
        abort(400, "Type a question.")
    recording = str(data.get("recording") or "").strip() or None
    if recording:
        _recording(recording)  # 404 unless it's a recording in the output folder
    client = None
    if os.getenv("OPENAI_API_KEY"):
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    try:
        result = ask_lib.ask(question, app.config["OUTPUT_DIR"], client, analysis.default_model(), recording=recording)
    except Exception as e:  # the AI provider failed: still show the passages
        traceback.print_exc()
        result = ask_lib.ask(question, app.config["OUTPUT_DIR"], recording=recording)
        result["error"] = str(e)
    sources = [{"n": i, "label": ask_lib.label(p), "title": p.get("title"), "text": p["text"],
                "recording": p["recording"], "time": p.get("time")} for i, p in enumerate(result["sources"], 1)]
    if result.get("whole"):  # all of the recording was sent: return only what the answer cites
        cited = ask_lib.cited_numbers(result.get("answer"))
        sources = [p for p in sources if p["n"] in cited]
    result["sources"] = sources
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
        return jsonify([_public(dict(j, log=list(j.get("log") or []))) for j in jobs])


def _get_job(job_id):
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        return dict(job, log=list(job.get("log") or []))


@app.get("/api/jobs/<job_id>")
def get_job(job_id):
    return jsonify(_public(_get_job(job_id)))


@app.post("/api/jobs/<job_id>/cancel")
def cancel_job(job_id):
    """Cancel a queued job now, or ask a running one to stop at its next step."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        if job["status"] == "queued":
            job.update(status="cancelled", error="Cancelled before it started.", finished_at=time.time())
            upload_dir = job.get("_upload_dir")
            if upload_dir:
                shutil.rmtree(upload_dir, ignore_errors=True)
        elif job["status"] == "running":
            job["cancel_requested"] = True
        else:
            abort(400, "This job has already finished.")
        _save_jobs()
        return jsonify(_public(dict(job, log=list(job.get("log") or []))))


@app.delete("/api/jobs/<job_id>")
def remove_job(job_id):
    """Remove a finished job from the list. Its output files stay on disk."""
    with _jobs_lock:
        job = _jobs.get(job_id)
        if not job:
            abort(404)
        if job["status"] not in FINISHED:
            abort(400, "Only finished jobs can be removed.")
        del _jobs[job_id]
        _save_jobs()
    return "", 204


def _recording(name):
    directory = editor.recording_dir(app.config["OUTPUT_DIR"], name)
    if not directory:
        abort(404, f"No transcript to edit for {name!r}.")
    return directory


@app.get("/edit")
@app.get("/edit/<name>")
def edit_page(name=None):
    if name:
        _recording(name)
    return render_template("editor.html", name=name, recordings=editor.list_recordings(app.config["OUTPUT_DIR"]),
                           has_openai=bool(os.getenv("OPENAI_API_KEY")))


@app.get("/api/recordings/<name>/transcript")
def get_transcript(name):
    return jsonify(editor.load(_recording(name)))


@app.post("/api/recordings/<name>/transcript")
def save_transcript(name):
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400, "Send JSON with segments and names.")
    try:
        files = editor.save(_recording(name), data.get("segments"), data.get("names"))
    except ValueError as e:
        abort(400, str(e))
    return jsonify({"saved": files})


@app.post("/api/recordings/<name>/fixes")
def save_fix(name):
    """Remember a find & replace from the editor in transcript_fixes.json, for clean_transcripts.py."""
    _recording(name)
    data = request.get_json(silent=True) or {}
    path = os.path.abspath(os.getenv("AUDIOBAKED_FIXES_FILE") or clean_transcripts.DEFAULT_FIXES_FILE)
    try:
        added = editor.add_fix(path, data.get("find", ""), data.get("replace", ""), f"editor: {name}")
    except ValueError as e:
        abort(400, str(e))
    return jsonify({"added": added, "file": os.path.basename(path)})


@app.get("/api/recordings/<name>/audio")
def recording_audio(name):
    directory = _recording(name)
    audio = editor.audio_file(directory)
    if not audio:
        abort(404, "No audio kept for this recording.")
    return send_from_directory(directory, audio)  # supports Range requests, so seeking works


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


def _session_value(token):
    """What the login cookie holds: derived from the token, so the cookie doesn't reveal it."""
    return hmac.new(token.encode(), b"audiobaked-session-v1", hashlib.sha256).hexdigest()


def _authorized(token):
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer ") and hmac.compare_digest(header[7:].strip().encode(), token.encode()):
        return True
    cookie = request.cookies.get(TOKEN_COOKIE, "")
    return bool(cookie) and hmac.compare_digest(cookie.encode(), _session_value(token).encode())


def _safe_next(target):
    """Only redirect back to a path on this server."""
    return target if target and target.startswith("/") and not target.startswith("//") and "\\" not in target else "/"


@app.before_request
def require_token():
    token = app.config.get("TOKEN")
    if not token or request.path in OPEN_PATHS or _authorized(token):
        return None
    if request.path.startswith("/api/"):
        return jsonify({"error": "Log in first: this server needs its access token."}), 401
    return redirect("/login?next=" + _quote(request.full_path.rstrip("?")))


def _quote(text):
    from urllib.parse import quote
    return quote(text, safe="")


def _login_response(target):
    response = redirect(_safe_next(target))
    response.set_cookie(TOKEN_COOKIE, _session_value(app.config["TOKEN"]), max_age=30 * 24 * 3600,
                        httponly=True, samesite="Strict", secure=request.is_secure)
    return response


@app.route("/login", methods=["GET", "POST"])
def login():
    token = app.config.get("TOKEN")
    target = request.values.get("next") or "/"
    if not token:
        return redirect(_safe_next(target))
    error = None
    if request.method == "POST":
        given = (request.form.get("token") or "").strip()
        if given and hmac.compare_digest(given.encode(), token.encode()):
            return _login_response(target)
        time.sleep(1)  # slow down guessing
        error = "That's not the token."
    return render_template("login.html", next=_safe_next(target), error=error), 401 if error else 200


@app.post("/logout")
def logout():
    response = redirect("/login")
    response.delete_cookie(TOKEN_COOKIE)
    return response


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
    parser.add_argument("--token", default=None,
                        help="Ask for this access token (default: AUDIOBAKED_TOKEN). Prefer the variable: "
                             "a flag shows up in the process list.")
    parser.add_argument("--notify", default=None, metavar="URL",
                        help="POST each finished job to this webhook, Slack-compatible (default: AUDIOBAKED_WEBHOOK_URL)")
    args = parser.parse_args()
    try:
        app.config["WEBHOOK"] = notify.webhook_url(args.notify)
    except ValueError as e:
        parser.error(f"--notify: {e}")
    if args.token is not None:
        app.config["TOKEN"] = args.token.strip() or None
    if app.config["TOKEN"] and len(app.config["TOKEN"]) < 12:
        print("⚠️  The access token is short and easy to guess; use 12+ random characters, e.g.\n"
              "   python -c \"import secrets; print(secrets.token_urlsafe(18))\"")
    if not app.config["TOKEN"] and args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"⚠️  Listening on {args.host} with no access token: anyone who can reach this port can use it. "
              "Set AUDIOBAKED_TOKEN to require one.")

    app.config["OUTPUT_DIR"] = os.path.abspath(args.output_dir)
    os.makedirs(app.config["OUTPUT_DIR"], exist_ok=True)
    restored = load_jobs(app.config["OUTPUT_DIR"])
    if restored:
        print(f"Restored {restored} job(s) from {os.path.join(app.config['OUTPUT_DIR'], JOBS_FILE)}")
    ensure_worker()
    print(f"🍃 AudioBaked web UI on http://{args.host}:{args.port}  (outputs: {app.config['OUTPUT_DIR']})"
          + ("  🔒 token required" if app.config["TOKEN"] else "")
          + ("  🔔 webhook on" if app.config["WEBHOOK"] else ""))
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
