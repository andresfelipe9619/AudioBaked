"""Tests for speakers.py and the speaker-name step in main.py."""
import argparse
import json
from types import SimpleNamespace

import pytest

from audiobaked import speakers
TXT = "SPEAKER_01: Hola, soy Ana.\nSPEAKER_00: Hola Ana, yo soy Luis.\nSPEAKER_01: Empecemos.\n"
SRT = ("1\n00:00:00,000 --> 00:00:01,000\nSPEAKER_01: Hola, soy Ana.\n\n"
       "2\n00:00:01,000 --> 00:00:02,000\nSPEAKER_00: Hola Ana, yo soy Luis.\n\n")


class FakeClient:
    def __init__(self, reply):
        self.calls = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages):
        self.calls.append((model, messages))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=self.reply))])


def test_labels_in_order_of_appearance():
    assert speakers.labels_in_order(TXT) == ["SPEAKER_01", "SPEAKER_00"]
    assert speakers.labels_in_order(SRT) == ["SPEAKER_01", "SPEAKER_00"]
    assert speakers.labels_in_order("SPEAKER_UNKNOWN: hi\nno label here") == []


def test_names_in_order_follow_first_appearance():
    labels = speakers.labels_in_order(TXT)
    assert speakers.parse_names("Ana, Luis", labels) == {"SPEAKER_01": "Ana", "SPEAKER_00": "Luis"}
    assert speakers.parse_names("Ana", labels) == {"SPEAKER_01": "Ana"}
    assert speakers.parse_names(",Luis", labels) == {"SPEAKER_00": "Luis"}
    assert speakers.parse_names("Ana,Luis,Extra", labels) == {"SPEAKER_01": "Ana", "SPEAKER_00": "Luis"}


def test_explicit_pairs():
    assert speakers.parse_names("speaker_00=Luis, SPEAKER_01 = Ana María", []) == {
        "SPEAKER_00": "Luis", "SPEAKER_01": "Ana María"}
    with pytest.raises(ValueError):
        speakers.parse_names("SPEAKER_00=Luis, Ana", [])
    with pytest.raises(ValueError):
        speakers.parse_names("BOB=Luis", [])


def test_apply_names_only_touches_line_labels():
    text = TXT + "SPEAKER_00: I said SPEAKER_01: is wrong\n"
    out = speakers.apply_names(text, {"SPEAKER_00": "Luis", "SPEAKER_01": "Ana"})
    assert out.splitlines() == [
        "Ana: Hola, soy Ana.", "Luis: Hola Ana, yo soy Luis.", "Ana: Empecemos.",
        "Luis: I said SPEAKER_01: is wrong",
    ]
    assert speakers.apply_names(SRT, {"SPEAKER_01": "Ana"}).count("Ana: Hola, soy Ana.") == 1


def test_guess_parses_json_and_ignores_junk():
    client = FakeClient('Sure! ```json\n{"SPEAKER_01": "Ana", "SPEAKER_00": null, "SPEAKER_09": "Ghost"}\n```')
    assert speakers.guess_names(TXT, client, model="m", log=lambda _: None) == {"SPEAKER_01": "Ana"}
    model, messages = client.calls[0]
    assert model == "m" and "SPEAKER_01, SPEAKER_00" in messages[1]["content"]
    assert speakers.guess_names(TXT, FakeClient("no idea"), model="m", log=lambda _: None) == {}
    assert speakers.guess_names(TXT, FakeClient("{not json"), model="m", log=lambda _: None) == {}


def test_resolve_explicit_names_win_over_guesses(tmp_path):
    names_file = tmp_path / "names.json"
    names_file.write_text(json.dumps({"SPEAKER_00": "Lucho"}))
    client = FakeClient('{"SPEAKER_00": "Luis", "SPEAKER_01": "Ana"}')
    mapping = speakers.resolve(TXT, names=None, names_file=str(names_file), guess=True, client=client,
                               model="m", log=lambda _: None)
    assert mapping == {"SPEAKER_00": "Lucho", "SPEAKER_01": "Ana"}
    mapping = speakers.resolve(TXT, names="Annie", guess=True, client=client, model="m", log=lambda _: None)
    assert mapping == {"SPEAKER_00": "Luis", "SPEAKER_01": "Annie"}


def test_resolve_without_labels_or_client():
    logs = []
    assert speakers.resolve("SPEAKER_UNKNOWN: hi", names="Ana", log=logs.append) == {}
    assert "skipped" in logs[0]
    assert speakers.resolve(TXT, guess=True, client=None, log=lambda _: None) == {}


def test_names_are_cleaned():
    assert speakers.parse_names("  Ana\n María: ", ["SPEAKER_00"]) == {"SPEAKER_00": "Ana María"}
    assert len(speakers.clean_name("x" * 100)) == speakers.MAX_NAME_CHARS


def test_rename_files_and_mapping_file(tmp_path):
    txt, srt = tmp_path / "call.txt", tmp_path / "call.srt"
    txt.write_text(TXT, encoding="utf-8")
    srt.write_text(SRT, encoding="utf-8")
    files = speakers.sibling_files(str(txt))
    assert files == [str(txt), str(srt)]
    changed = speakers.rename_files(files, {"SPEAKER_01": "Ana"})
    assert changed == files
    assert txt.read_text(encoding="utf-8").startswith("Ana: Hola")
    assert "Ana: Hola, soy Ana." in srt.read_text(encoding="utf-8")
    assert speakers.rename_files(files, {"SPEAKER_01": "Ana"}) == []  # already renamed

    speakers.save_mapping({"SPEAKER_01": "Ana"}, str(tmp_path))
    speakers.save_mapping({"SPEAKER_00": "Luis"}, str(tmp_path))  # merges
    assert json.loads((tmp_path / "speakers.json").read_text()) == {"SPEAKER_01": "Ana", "SPEAKER_00": "Luis"}


def test_cli_renames_in_place(tmp_path, monkeypatch, capsys):
    txt = tmp_path / "call.txt"
    txt.write_text(TXT, encoding="utf-8")
    monkeypatch.setattr("sys.argv", ["speakers.py", str(txt), "--names", "Ana,Luis"])
    speakers.main()
    assert txt.read_text(encoding="utf-8").splitlines()[:2] == ["Ana: Hola, soy Ana.", "Luis: Hola Ana, yo soy Luis."]
    assert "1 file(s) updated" in capsys.readouterr().out  # no .srt sibling here


# --- main.py integration ------------------------------------------------------

def test_main_names_speakers_after_transcription(tmp_path):
    from audiobaked import main
    txt, srt = tmp_path / "call.txt", tmp_path / "call.srt"
    txt.write_text(TXT, encoding="utf-8")
    srt.write_text(SRT, encoding="utf-8")
    args = argparse.Namespace(speaker_names="Ana,Luis", speaker_names_file=None, guess_speaker_names=False)
    out = main.name_speakers(TXT, [str(txt), str(srt)], str(tmp_path), args)
    assert out.startswith("Ana: Hola, soy Ana.\nLuis:")
    assert txt.read_text(encoding="utf-8") == out
    assert "Luis: Hola Ana" in srt.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "speakers.json").read_text()) == {"SPEAKER_01": "Ana", "SPEAKER_00": "Luis"}


def test_main_without_name_options_changes_nothing(tmp_path):
    from audiobaked import main
    assert main.name_speakers(TXT, [], str(tmp_path), SimpleNamespace()) == TXT
    assert not (tmp_path / "speakers.json").exists()


def test_main_cli_rejects_bad_names_before_transcribing(monkeypatch, capsys):
    from audiobaked import main
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp3", "--speaker-names", "SPEAKER_00=Luis,Ana"])
    with pytest.raises(SystemExit):
        main.main()
    assert "SPEAKER_NN=Name" in capsys.readouterr().err


def test_sibling_files_include_vtt(tmp_path):
    from audiobaked import speakers as sp
    for ext in (".txt", ".srt", ".vtt", ".ass"):
        (tmp_path / f"call{ext}").write_text("SPEAKER_00: hola\n", encoding="utf-8")
    found = sp.sibling_files(str(tmp_path / "call.txt"))
    assert sorted(p.rsplit(".", 1)[1] for p in found) == ["srt", "txt", "vtt"]
