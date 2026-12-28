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
    assert data["segments"][0] == {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "Hola a todos.",
                                   "words": None}
    assert data["audio"] == "call_listen.m4a" and data["karaoke"] is True


def test_save_rewrites_files(tmp_path):
    d = make_recording(tmp_path, karaoke=True)
    files = editor.save(str(d), [
        {"text": "Hola a  todos.", "speaker": "SPEAKER_00"},          # whitespace only: words kept
        {"text": "Buenas tardes, equipo.", "speaker": "SPEAKER_00"},  # text and speaker changed
        {"text": "  ", "speaker": "SPEAKER_01"},                       # deleted
    ], {"SPEAKER_00": " Ana ", "SPEAKER_01": "", "bogus": "x"})
    assert files == ["call_segments.json", "call.txt", "call.srt", "call.vtt", "call.ass", "call_speakers.csv"]
    assert "Ana,SPEAKER_00,4.0,100.0,1," in (d / "call_speakers.csv").read_text(encoding="utf-8-sig")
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


def saved_segments(d):
    return json.loads((d / "call_segments.json").read_text())


def test_split_keeps_word_timings(tmp_path):
    d = make_recording(tmp_path)
    editor.save(str(d), [
        {"text": "Hola", "speaker": "SPEAKER_00", "src": [0]},
        {"text": "a todos.", "speaker": "SPEAKER_01", "src": [0]},
        {"text": "Buenas tardes.", "speaker": "SPEAKER_01", "src": [1]},
        {"text": "eh", "speaker": "SPEAKER_01", "src": [2]}], {})
    segs = saved_segments(d)
    assert [(s["text"], s["start"], s["end"]) for s in segs[:2]] == [("Hola", 0.0, 0.5), ("a todos.", 0.6, 2.0)]
    assert [w["word"] for w in segs[1]["words"]] == ["a", "todos."]
    assert segs[1]["speaker"] == "SPEAKER_01" and segs[1]["words"][0].get("speaker") is None
    assert (d / "call.txt").read_text(encoding="utf-8").splitlines()[:2] == ["SPEAKER_00: Hola", "SPEAKER_01: a todos."]


def test_split_with_edited_text_shares_time_by_length(tmp_path):
    d = make_recording(tmp_path)
    editor.save(str(d), [
        {"text": "Hola a todos.", "src": [0]},
        {"text": "Buenas", "src": [1]}, {"text": "tardes!", "src": [1]},
        {"text": "eh", "src": [2]}], {})
    segs = saved_segments(d)
    assert segs[0]["words"] and segs[0]["start"] == 0.0  # untouched line keeps everything
    assert segs[1]["start"] == 2.0 and segs[2]["end"] == 4.0 and segs[1]["end"] == segs[2]["start"]
    assert abs(segs[1]["end"] - (2.0 + 2.0 * 6 / 13)) < 1e-9 and segs[1]["words"] == []


def test_merge(tmp_path):
    d = make_recording(tmp_path)
    editor.save(str(d), [
        {"text": "Hola a todos.", "src": [0]},
        {"text": "Buenas tardes. eh", "speaker": "SPEAKER_01", "src": [1, 2]}], {})
    segs = saved_segments(d)
    assert len(segs) == 2 and (segs[1]["start"], segs[1]["end"], segs[1]["text"]) == (2.0, 6.0, "Buenas tardes. eh")


@pytest.mark.parametrize("edits", [
    [{"text": "a", "src": [0]}, {"text": "b", "src": [2]}],  # segment 1 missing
    [{"text": "a", "src": [0, 1]}, {"text": "b", "src": [1, 2]}],  # overlap
    [{"text": "a", "src": [0]}, {"text": "b", "src": [1]}, {"text": "c", "src": [0]}, {"text": "d", "src": [2]}],
    [{"text": "a", "src": [0, 2]}, {"text": "b", "src": [1]}],  # not a run
    [{"text": "a", "src": "0"}],
])
def test_bad_groups_are_refused(tmp_path, edits):
    d = make_recording(tmp_path)
    with pytest.raises(ValueError, match="Reload"):
        editor.save(str(d), edits, {})


def test_add_fix(tmp_path):
    path = str(tmp_path / "transcript_fixes.json")
    assert editor.add_fix(path, "  Andres  Felipe ", "Andrés Felipe", "editor: call") is True
    assert editor.add_fix(path, "Andres Felipe", "Andrés Felipe", "again") is False
    assert editor.add_fix(path, "c++", "C++", "x") is True
    fixes = json.load(open(path, encoding="utf-8"))
    assert fixes[0] == {"pattern": r"\bAndres\ Felipe\b", "replacement": "Andrés Felipe", "why": "editor: call"}
    from audiobaked import clean_transcripts
    pairs = clean_transcripts.load_fixes(path)
    assert clean_transcripts.clean("andres felipe and c++ but Andresfelipe", pairs) == "Andrés Felipe and C++ but Andresfelipe"
    with pytest.raises(ValueError):
        editor.add_fix(path, "  ", "x", "")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(ValueError, match="not valid JSON"):
        editor.add_fix(str(tmp_path / "bad.json"), "a", "b", "")


def test_split_with_respelled_word_still_cuts_at_words(tmp_path):
    d = make_recording(tmp_path)
    editor.save(str(d), [{"text": "Hola", "src": [0]}, {"text": "a todas.", "src": [0]},
                         {"text": "Buenas tardes.", "src": [1]}, {"text": "eh", "src": [2]}], {})
    segs = saved_segments(d)
    assert (segs[0]["end"], segs[1]["start"]) == (0.5, 0.6)
    assert segs[0]["words"] and segs[1]["words"] == []  # changed piece: evenly timed


def test_word_scores(tmp_path, monkeypatch):
    seg = {"text": "Hola a todos.", "words": [{"word": "Hola", "start": 0.0, "score": 0.9},
                                              {"word": "a", "start": 0.6, "score": 0.0012},
                                              {"word": "todos.", "start": 0.8}]}
    assert editor.word_scores(seg) == [[0.0, 0.9], [0.6, 0.001], [0.8, None]]
    assert editor.word_scores(dict(seg, text="Hola a todos ellos.")) is None  # edited: no longer lines up
    assert editor.word_scores({"text": "x", "words": [{"word": "x", "start": 0, "probability": 0.2}]}) == [[0, 0.2]]
    assert editor.word_scores({"text": "x", "words": [{"word": "x", "start": 0}]}) is None
    d = make_recording(tmp_path)
    data = editor.load(str(d))
    assert data["segments"][0]["words"] is None and data["segments"][1]["words"] is None  # fixture has no scores
    assert data["doubt_score"] == 0.5
    monkeypatch.setenv("AUDIOBAKED_DOUBT_SCORE", "0.3")
    assert editor.doubt_score() == 0.3
    monkeypatch.setenv("AUDIOBAKED_DOUBT_SCORE", "lots")
    assert editor.doubt_score() == 0.5


def test_scores_survive_a_split(tmp_path):
    d = make_recording(tmp_path)
    segs = saved_segments(d)
    for w, score in zip(segs[0]["words"], (0.9, 0.1, 0.8)):
        w["score"] = score
    (d / "call_segments.json").write_text(json.dumps(segs))
    editor.save(str(d), [{"text": "Hola a", "src": [0]}, {"text": "todos.", "src": [0]},
                         {"text": "Buenas tardes.", "src": [1]}, {"text": "eh", "src": [2]}], {})
    data = editor.load(str(d))
    assert data["segments"][0]["words"] == [[0.0, 0.9], [0.6, 0.1]]
    assert data["segments"][1]["words"] == [[0.8, 0.8]]


def test_load_has_stats(tmp_path):
    d = make_recording(tmp_path)
    (d / "speakers.json").write_text('{"SPEAKER_01": "Luis"}', encoding="utf-8")
    stats = editor.load(str(d))["stats"]
    assert [(e["speaker"], e["turns"]) for e in stats] == [("Luis", 1), ("SPEAKER_00", 1)]
