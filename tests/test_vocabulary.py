"""Vocabulary hints (initial prompt, hotwords) in main.py."""
import argparse

import pytest

from audiobaked import main
import whisperx


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("WHISPER_INITIAL_PROMPT", raising=False)
    monkeypatch.delenv("WHISPER_HOTWORDS", raising=False)


def ns(**kw):
    base = dict(initial_prompt=None, initial_prompt_file=None, hotwords=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_nothing_set_means_no_options():
    assert main.vocabulary_options(ns()) == {}
    assert main.vocabulary_options(argparse.Namespace()) == {}  # e.g. an older caller


def test_precedence(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPER_INITIAL_PROMPT", "from env")
    assert main.vocabulary_options(ns()) == {"initial_prompt": "from env"}
    assert main.vocabulary_options(ns(initial_prompt="from flag")) == {"initial_prompt": "from flag"}
    f = tmp_path / "prompt.txt"
    f.write_text("  Reunión con Ana Gómez sobre Supabase.\n", encoding="utf-8")
    assert main.vocabulary_options(ns(initial_prompt="from flag", initial_prompt_file=str(f))) == {
        "initial_prompt": "Reunión con Ana Gómez sobre Supabase."}


def test_hotwords(monkeypatch):
    monkeypatch.setenv("WHISPER_HOTWORDS", "Bogotá")
    assert main.vocabulary_options(ns()) == {"hotwords": "Bogotá"}
    assert main.vocabulary_options(ns(hotwords=" Supabase, Next.js ", initial_prompt="x")) == {
        "initial_prompt": "x", "hotwords": "Supabase, Next.js"}


def test_options_reach_whisperx(monkeypatch, tmp_path):
    seen = {}

    class Model:
        def transcribe(self, audio, batch_size, language=None):
            return {"language": "es", "segments": []}

    def load_model(*args, **kwargs):
        seen.update(kwargs)
        return Model()

    monkeypatch.setattr(whisperx, "load_model", load_model, raising=False)
    monkeypatch.setattr(whisperx, "load_audio", lambda p: "audio", raising=False)
    monkeypatch.setattr(whisperx, "load_align_model", lambda **k: (None, None), raising=False)
    monkeypatch.setattr(whisperx, "align", lambda *a, **k: {"segments": []}, raising=False)
    monkeypatch.setattr(main, "HF_TOKEN", None)

    main.transcribe("x.mp3", "tiny", str(tmp_path), "es", None, {"initial_prompt": "Supabase"})
    assert seen["asr_options"] == {"initial_prompt": "Supabase"}
    main.transcribe("x.mp3", "tiny", str(tmp_path))
    assert seen["asr_options"] is None


def test_cli_rejects_missing_prompt_file(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp3", "--initial-prompt-file", "/nope/prompt.txt"])
    with pytest.raises(SystemExit):
        main.main()
    assert "--initial-prompt-file" in capsys.readouterr().err
