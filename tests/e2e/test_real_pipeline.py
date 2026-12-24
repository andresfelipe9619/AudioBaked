"""End-to-end smoke test: the real WhisperX pipeline on a few seconds of synthetic speech.

Skipped unless AUDIOBAKED_E2E=1, because it needs the full install (WhisperX,
torch), ffmpeg, espeak-ng to make the speech, and downloads the "tiny" model
(about 75 MB) plus an alignment model on the first run. It runs in
subprocesses, so the stubs in tests/conftest.py don't apply.

    AUDIOBAKED_E2E=1 python -m pytest tests/e2e -v

It catches what the stubbed suite can't: a WhisperX, torch or pyannote release
that breaks the import or the transcribe/align calls.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SENTENCE = "Hello world. This is a smoke test for the audio pipeline."

pytestmark = pytest.mark.skipif(os.getenv("AUDIOBAKED_E2E") != "1", reason="set AUDIOBAKED_E2E=1 to run")


def run(*args, timeout=900):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "OPENAI_API_KEY")}  # no network services
    env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)


def test_heavy_imports():
    """The imports main.py needs when it transcribes, diarization included (the torchaudio pitfall)."""
    r = run("-c", "import torch, torchaudio, whisperx\n"
                  "from whisperx.diarize import DiarizationPipeline\n"
                  "print(torch.__version__, torchaudio.__version__)")
    assert r.returncode == 0, r.stderr[-3000:]
    torch_v, audio_v = r.stdout.split()
    assert torch_v.split("+")[0].rsplit(".", 1)[0] == audio_v.split("+")[0].rsplit(".", 1)[0], r.stdout


@pytest.fixture(scope="module")
def speech(tmp_path_factory):
    tts = shutil.which("espeak-ng") or shutil.which("espeak")
    if not tts or not shutil.which("ffmpeg"):
        pytest.skip("needs espeak-ng and ffmpeg")
    folder = tmp_path_factory.mktemp("e2e")
    raw, clip = folder / "raw.wav", folder / "smoke.mp3"
    subprocess.run([tts, "-v", "en-us", "-s", "150", "-w", str(raw), SENTENCE], check=True)
    # Pad with silence and encode to mp3, like a real recording.
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-af", "adelay=1000,apad=pad_dur=1",
                    "-ar", "44100", str(clip)], check=True)
    return folder, clip


def test_transcribe_tiny(speech):
    folder, clip = speech
    out = folder / "out"
    r = run("main.py", str(clip), "--model", "tiny", "--language", "en", "--export-only",
            "--clean-audio", "--output-dir", str(out))
    assert r.returncode == 0, (r.stdout + r.stderr)[-4000:]
    print(r.stdout[-2000:])

    rec = out / "smoke"
    text = (rec / "smoke.txt").read_text(encoding="utf-8")
    assert text.startswith("SPEAKER_UNKNOWN: "), text  # no HF_TOKEN: diarization skipped
    words = text.lower()
    assert "hello" in words and ("smoke" in words or "test" in words), text

    segments = json.loads((rec / "smoke_segments.json").read_text())
    timed = [w for s in segments for w in s["words"] if "start" in w]
    assert timed, "alignment produced no word timings"
    assert 0.5 < timed[0]["start"] < 2.5, timed[0]  # the speech starts after one second of silence
    assert timed[-1]["end"] <= 8

    srt = (rec / "smoke.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:0") and "-->" in srt
    assert (rec / "smoke.vtt").read_text(encoding="utf-8").startswith("WEBVTT")

    # A re-run reuses the transcript and only adds the missing karaoke file: no model is loaded.
    r2 = run("main.py", str(clip), "--export-only", "--karaoke", "--output-dir", str(out), timeout=120)
    assert r2.returncode == 0, (r2.stdout + r2.stderr)[-4000:]
    assert "Transcribing" not in r2.stdout and (rec / "smoke.ass").is_file()
