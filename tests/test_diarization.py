"""Speaker-count hints and DiarizationPipeline compatibility in main.py."""
import argparse
import types

import pytest

from audiobaked import main
import whisperx


def make_args(**kw):
    base = dict(num_speakers=None, min_speakers=None, max_speakers=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_speaker_hints_only_includes_given_values():
    assert main.speaker_hints(make_args()) == {}
    assert main.speaker_hints(make_args(num_speakers=2)) == {"num_speakers": 2}
    assert main.speaker_hints(make_args(min_speakers=2, max_speakers=4)) == {"min_speakers": 2, "max_speakers": 4}
    assert main.speaker_hints(types.SimpleNamespace()) == {}  # e.g. the web UI's namespace


def test_pipeline_uses_token_keyword(monkeypatch):
    seen = {}

    class Pipeline:
        def __init__(self, token=None, device=None):
            seen.update(token=token, device=device)

    monkeypatch.setattr(whisperx.diarize, "DiarizationPipeline", Pipeline, raising=False)
    monkeypatch.setattr(main, "HF_TOKEN", "hf_x")
    main.load_diarization_pipeline("cpu")
    assert seen == {"token": "hf_x", "device": "cpu"}


def test_pipeline_falls_back_to_use_auth_token(monkeypatch):
    seen = {}

    class OldPipeline:
        def __init__(self, use_auth_token=None, device=None):
            seen.update(use_auth_token=use_auth_token)

    monkeypatch.setattr(whisperx.diarize, "DiarizationPipeline", OldPipeline, raising=False)
    monkeypatch.setattr(main, "HF_TOKEN", "hf_old")
    main.load_diarization_pipeline("cpu")
    assert seen == {"use_auth_token": "hf_old"}


@pytest.fixture
def fake_whisperx(monkeypatch, tmp_path):
    calls = {}

    class Model:
        def transcribe(self, audio, batch_size, language=None):
            return {"language": "en", "segments": []}

    class Pipeline:
        def __init__(self, token=None, device=None):
            pass

        def __call__(self, audio, **kwargs):
            calls["diarize_kwargs"] = kwargs
            return "segments"

    def assign(diarize_segments, result):
        for i, seg in enumerate(result["segments"]):
            seg["speaker"] = f"SPEAKER_0{i % 2}"
        return result

    monkeypatch.setattr(whisperx, "load_model", lambda *a, **k: Model(), raising=False)
    monkeypatch.setattr(whisperx, "load_audio", lambda path: "audio", raising=False)
    monkeypatch.setattr(whisperx, "load_align_model", lambda **k: (None, None), raising=False)
    monkeypatch.setattr(whisperx, "align", lambda *a, **k: {"segments": [
        {"start": 0.0, "end": 1.5, "text": " Hola, soy Ana."},
        {"start": 1.5, "end": 3.0, "text": " Y yo Luis."},
    ]}, raising=False)
    monkeypatch.setattr(whisperx, "assign_word_speakers", assign, raising=False)
    monkeypatch.setattr(whisperx.diarize, "DiarizationPipeline", Pipeline, raising=False)
    monkeypatch.setattr(main, "HF_TOKEN", "hf_x")
    return calls


def test_transcribe_passes_hints_to_diarization(fake_whisperx, tmp_path):
    srt, txt, transcript, base = main.transcribe("call.mp3", "tiny", str(tmp_path), None, {"num_speakers": 2})
    assert fake_whisperx["diarize_kwargs"] == {"num_speakers": 2}
    assert transcript == "SPEAKER_00: Hola, soy Ana.\nSPEAKER_01: Y yo Luis."
    assert open(srt, encoding="utf-8").read().startswith("1\n00:00:00,000 --> 00:00:01,500\nSPEAKER_00: Hola, soy Ana.")


def test_transcribe_without_hints(fake_whisperx, tmp_path):
    main.transcribe("call.mp3", "tiny", str(tmp_path))
    assert fake_whisperx["diarize_kwargs"] == {}


@pytest.mark.parametrize("argv, message", [
    (["--num-speakers", "0", "x.mp3"], "--num-speakers must be at least 1"),
    (["--min-speakers", "3", "--max-speakers", "2", "x.mp3"], "cannot be greater"),
])
def test_cli_rejects_bad_speaker_counts(monkeypatch, capsys, argv, message):
    monkeypatch.setattr("sys.argv", ["main.py", *argv])
    with pytest.raises(SystemExit):
        main.main()
    assert message in capsys.readouterr().err
