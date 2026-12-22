"""Transcript editor backend (editor.py)."""
import json
import os

import pytest

from audiobaked import editor, subtitles


def make_recording(root, name="call", karaoke=False, max_chars=28):
    d = root / name
    d.mkdir(parents=True)
    segments = [
        {"start": 0.0, "end": 2.0, "text": " Hola a todos.", "speaker": "SPEAKER_00",
         "words": [{"word": "Hola", "start": 0.0, "end": 0.5, "speaker": "SPEAKER_00"},
                   {"word": "a", "start": 0.6, "end": 0.7}, {"word": "todos.", "start": 0.8, "end": 1.5}]},
        {"start": 2.0, "end": 4.0, "text": "Buenas tardes.", "speaker": "SPEAKER_01", "words": []},
        {"start": 4.0, "end": 6.0, "text": "eh", "speaker": "SPEAKER_01", "words": []},
    ]
    subtitles.save_segments(segments, str(d / f"{name}_segments.json"))
    cues = subtitles.build_cues(segments, max_chars, 1)
    subtitles.write_all(cues, str(d / name), karaoke=karaoke)
    (d / f"{name}.txt").write_text("SPEAKER_00: Hola a todos.\n", encoding="utf-8")
    return d


def test_recording_dir_rejects_paths(tmp_path):
    make_recording(tmp_path)
    (tmp_path / "other").mkdir()
    assert editor.recording_dir(str(tmp_path), "call") == str(tmp_path / "call")
    for bad in ("other", "../call", "call/..", ".", "..", "", ".hidden", "missing"):
        assert editor.recording_dir(str(tmp_path), bad) is None
    assert editor.list_recordings(str(tmp_path)) == ["call"]


def test_load(tmp_path):
    d = make_recording(tmp_path, karaoke=True)
    (d / "speakers.json").write_text('{"SPEAKER_00": "Ana"}', encoding="utf-8")
    assert editor.load(str(d))["audio"] is None
    (d / "call.mp3").write_bytes(b"x")
    (d / "call_listen.m4a").write_bytes(b"x")
    data = editor.load(str(d))
    assert data["labels"] == ["SPEAKER_00", "SPEAKER_01"] and data["names"] == {"SPEAKER_00": "Ana"}
    assert data["segments"][0] == {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Hola a todos."}
    assert data["audio"] == "call_listen.m4a" and data["karaoke"] is True


def test_save_rewrites_files(tmp_path):
    d = make_recording(tmp_path, karaoke=True)
    files = editor.save(str(d), [
        {"text": "Hola a  todos.", "speaker": "SPEAKER_00"},          # whitespace only: words kept
        {"text": "Buenas tardes, equipo.", "speaker": "SPEAKER_00"},  # text and speaker changed
        {"text": "  ", "speaker": "SPEAKER_01"},                       # deleted
    ], {"SPEAKER_00": " Ana ", "SPEAKER_01": "", "bogus": "x"})
    assert files == ["call_segments.json", "call.txt", "call.srt", "call.vtt", "call.ass"]
    segs = subtitles.load_segments(str(d / "call_segments.json"))
    assert len(segs) == 2 and len(segs[0]["words"]) == 3
    assert segs[1] == {"start": 2.0, "end": 4.0, "text": "Buenas tardes, equipo.", "speaker": "SPEAKER_00", "words": []}
    assert (d / "call.txt").read_text(encoding="utf-8") == "Ana: Hola a todos.\nAna: Buenas tardes, equipo.\n"
    srt = (d / "call.srt").read_text(encoding="utf-8")
    assert "Ana: Hola a todos." in srt and "SPEAKER_" not in srt and "eh" not in srt
    assert json.loads((d / "speakers.json").read_text()) == {"SPEAKER_00": "Ana"}


def test_save_keeps_the_line_length(tmp_path):
    d = make_recording(tmp_path, max_chars=20)
    text = "una frase bastante larga para partir en varias lineas"
    editor.save(str(d), [{"text": text, "speaker": "SPEAKER_00"}, {"text": "ok", "speaker": "SPEAKER_01"},
                         {"text": "eh", "speaker": "SPEAKER_01"}], {})
    assert editor.layout(str(d / "call.srt"))[0] <= 20
    assert not (d / "speakers.json").exists()  # nothing to name, no file


def test_save_errors(tmp_path):
    d = make_recording(tmp_path)
    with pytest.raises(ValueError, match="Reload"):
        editor.save(str(d), [{"text": "x"}], {})
    with pytest.raises(ValueError, match="speaker label"):
        editor.save(str(d), [{"text": "x", "speaker": "<script>"}] * 3, {})
    with pytest.raises(ValueError, match="empty"):
        editor.save(str(d), [{"text": ""}] * 3, {})


def test_layout_default(tmp_path):
    assert editor.layout(str(tmp_path / "missing.srt")) == (subtitles.DEFAULT_MAX_CHARS, subtitles.DEFAULT_MAX_LINES)
