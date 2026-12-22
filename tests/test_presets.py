"""Analysis prompt presets (analysis.py) and how main.py picks one."""
import argparse
from types import SimpleNamespace

import pytest

from audiobaked import analysis
BUILT_IN = {"general", "meeting", "client-call", "interview", "podcast", "lecture", "reel"}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("OPENAI_SYSTEM_PROMPT", "AUDIOBAKED_PRESET", "AUDIOBAKED_PROMPTS_DIR"):
        monkeypatch.delenv(name, raising=False)


def test_built_in_presets_exist_and_ask_for_the_transcript_language():
    assert BUILT_IN <= set(analysis.list_presets())
    for name in BUILT_IN:
        prompt = analysis.load_preset(name)
        assert len(prompt) > 200
        assert "same language as the transcript" in prompt


def test_unknown_or_unsafe_names_are_rejected():
    with pytest.raises(ValueError, match="Available"):
        analysis.load_preset("nope")
    for bad in ("../README", "a/b", "", ".hidden"):
        with pytest.raises(ValueError):
            analysis.load_preset(bad)


def test_precedence(monkeypatch, tmp_path):
    assert analysis.resolve_system_prompt() == (analysis.load_preset("general"), "preset general")
    monkeypatch.setenv("AUDIOBAKED_PRESET", "lecture")
    assert analysis.resolve_system_prompt()[1] == "preset lecture"
    monkeypatch.setenv("OPENAI_SYSTEM_PROMPT", "Be brief.")
    assert analysis.resolve_system_prompt() == ("Be brief.", "OPENAI_SYSTEM_PROMPT")
    assert analysis.resolve_system_prompt(preset="meeting")[1] == "preset meeting"
    custom = tmp_path / "mine.txt"
    custom.write_text("  My instructions.\n")
    assert analysis.resolve_system_prompt(preset="meeting", prompt_file=str(custom)) == (
        "My instructions.", f"file {custom}")


def test_personal_presets_dir_adds_and_overrides(monkeypatch, tmp_path):
    (tmp_path / "standup.md").write_text("Daily standup notes.")
    (tmp_path / "meeting.md").write_text("My own meeting prompt.")
    monkeypatch.setenv("AUDIOBAKED_PROMPTS_DIR", str(tmp_path))
    assert "standup" in analysis.list_presets()
    assert analysis.load_preset("standup") == "Daily standup notes."
    assert analysis.load_preset("meeting") == "My own meeting prompt."


def test_main_analysis_uses_the_preset(monkeypatch, tmp_path):
    from audiobaked import main
    sent = {}

    def create(model, messages):
        sent["instructions"] = messages[0]["content"]
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="REPORT"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: client)
    main.analyze_transcript("SPEAKER_00: hola", "call", str(tmp_path),
                            argparse.Namespace(preset="client-call", prompt_file=None, analysis_model="m", chunk_chars=None))
    assert sent["instructions"] == analysis.load_preset("client-call")
    assert (tmp_path / "call_analysis.md").read_text() == "REPORT"


def test_main_cli_rejects_unknown_preset_and_lists_presets(monkeypatch, capsys):
    from audiobaked import main
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp3", "--preset", "nope"])
    with pytest.raises(SystemExit):
        main.main()
    assert "Unknown preset" in capsys.readouterr().err

    printed = []
    monkeypatch.setattr(main.console, "print", lambda *a, **k: printed.append(" ".join(map(str, a))))
    monkeypatch.setattr("sys.argv", ["main.py", "--list-presets"])
    main.main()
    assert any("client-call" in line for line in printed)


def test_package_data_and_version(monkeypatch, capsys):
    import os
    import pytest
    import audiobaked
    from audiobaked import analysis, main
    assert os.path.dirname(analysis.PROMPTS_DIR) == os.path.dirname(audiobaked.__file__)
    monkeypatch.setattr("sys.argv", ["audiobaked", "--version"])
    with pytest.raises(SystemExit):
        main.main()
    assert capsys.readouterr().out.strip() == f"audiobaked {audiobaked.__version__}"
