"""subtitles.py: cue splitting, .srt/.vtt/.ass output, and the main.py wiring."""
import argparse
import json
import os
import shutil
import subprocess

import pytest

from audiobaked import main
from audiobaked import subtitles as subs
def words(text, start=0.0, step=0.4, gap_after=None):
    out, t = [], start
    for i, w in enumerate(text.split()):
        out.append({"word": w, "start": round(t, 3), "end": round(t + step - 0.05, 3)})
        t += step + (2.0 if gap_after == i else 0)
    return out


def segment(text, speaker="SPEAKER_00", **kw):
    ws = words(text, **kw)
    return {"start": ws[0]["start"], "end": ws[-1]["end"], "text": " " + text, "speaker": speaker, "words": ws}


def test_times():
    assert subs.format_srt_time(3661.9996) == "01:01:02,000"   # rounds, no "1000 ms"
    assert subs.format_vtt_time(1.5) == "00:00:01.500"
    assert subs.format_ass_time(62.345) == "0:01:02.35" or subs.format_ass_time(62.345) == "0:01:02.34"
    assert subs.format_srt_time(-1) == "00:00:00,000"


def test_wrap_balances_two_lines():
    assert subs.wrap("short enough for one line", 42) == ["short enough for one line"]
    assert subs.wrap("one two three four five six seven eight nine ten", 42) == [
        "one two three four five", "six seven eight nine ten"]
    lines = subs.wrap("this sentence is long enough to need two lines on screen", 42)
    assert len(lines) == 2 and all(len(l) <= 42 for l in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 8


def test_long_segment_is_split_into_short_cues():
    text = " ".join(f"word{i}" for i in range(60))
    cues = subs.build_cues([segment(text)], max_chars=30, max_lines=2)
    assert len(cues) > 4
    for cue in cues:
        assert len(cue["lines"]) <= 2 and all(len(l) <= 30 for l in cue["lines"])
        assert cue["end"] - cue["start"] <= subs.MAX_DURATION + 0.01
    assert " ".join(" ".join(c["lines"]) for c in cues) == text  # nothing lost or reordered
    assert all(a["end"] <= b["start"] for a, b in zip(cues, cues[1:]))  # no overlaps


def test_pause_starts_a_new_cue():
    cues = subs.build_cues([segment("hola qué tal bien gracias", gap_after=2)])
    assert [c["lines"] for c in cues] == [["hola qué tal"], ["bien gracias"]]


def test_untimed_words_and_segments_without_words():
    seg = segment("pagamos 2024 dólares")
    seg["words"][1] = {"word": "2024"}  # alignment can't time digits
    cue = subs.build_cues([seg])[0]
    assert cue["words"][1]["start"] == cue["words"][0]["end"] <= cue["words"][1]["end"] <= cue["words"][2]["start"]
    plain = subs.build_cues([{"start": 1, "end": 4, "text": "sin palabras", "speaker": None}])
    assert plain == [{"start": 1.0, "end": 4.0, "speaker": "SPEAKER_UNKNOWN", "lines": ["sin palabras"], "words": []}]
    assert subs.build_cues([{"start": 0, "end": 1, "text": "  "}]) == []


def test_srt_and_vtt_output():
    cues = subs.build_cues([segment("hola", "SPEAKER_00"), segment("buenas --> tardes", "SPEAKER_01", start=2)])
    srt = subs.to_srt(cues)
    assert srt.startswith("1\n00:00:00,000 --> 00:00:00,350\nSPEAKER_00: hola\n\n2\n")
    vtt = subs.to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:00.000 --> 00:00:00.350\nSPEAKER_00: hola\n")
    assert "SPEAKER_01: buenas -> tardes" in vtt  # "-->" would end the cue timing line


def test_karaoke_ass():
    cues = subs.build_cues([segment("hola {raro} mundo", start=1.0)], max_chars=10)
    ass = subs.to_ass(cues)
    assert "[Events]" in ass and "SPEAKER_00" not in ass
    lines = [l for l in ass.splitlines() if l.startswith("Dialogue:")]
    assert lines[0] == "Dialogue: 0,0:00:01.00,0:00:01.75,Karaoke,,0,0,0,,{\\kf40}hola\\N{\\kf35}(raro)"
    assert lines[1].endswith("{\\kf35}mundo")


def test_ffmpeg_filter_path_escapes():
    p = subs.ffmpeg_filter_path("/tmp/a b/it's [x]:y,z.srt")
    assert p == "/tmp/a b/it\\\\\\'s \\[x\\]\\\\:y\\,z.srt"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("karaoke", [False, True])
def test_burn_with_awkward_path(tmp_path, karaoke):
    folder = tmp_path / "it's [a]:b,c"
    folder.mkdir()
    video = folder / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:d=1",
                    "-f", "lavfi", "-i", "anullsrc", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video)],
                   check=True, capture_output=True)
    paths = subs.write_all(subs.build_cues([segment("hola mundo")]), str(folder / "clip"), karaoke=karaoke)
    out = main.burn_subtitles(str(video), paths["ass" if karaoke else "srt"], str(folder))
    assert os.path.getsize(out) > 0


def test_transcribe_writes_all_formats(monkeypatch, tmp_path):
    import whisperx

    seg = segment("hola a todos los que están aquí hoy en esta reunión tan larga de prueba")

    class Model:
        def transcribe(self, audio, batch_size, language=None):
            return {"language": "es", "segments": [seg]}

    monkeypatch.setattr(whisperx, "load_model", lambda *a, **k: Model(), raising=False)
    monkeypatch.setattr(whisperx, "load_audio", lambda p: "audio", raising=False)
    monkeypatch.setattr(whisperx, "load_align_model", lambda **k: (None, None), raising=False)
    monkeypatch.setattr(whisperx, "align", lambda *a, **k: {"segments": [seg, {"start": 9, "end": 9, "text": " "}]},
                        raising=False)
    monkeypatch.setattr(main, "HF_TOKEN", None)

    srt, txt, transcript, base = main.transcribe(
        "call.mp3", "tiny", str(tmp_path), sub_options={"max_chars": 20, "max_lines": 1, "karaoke": True})
    assert transcript == "SPEAKER_00: " + seg["text"].strip()
    assert (tmp_path / "call.txt").read_text(encoding="utf-8") == transcript + "\n"
    assert (tmp_path / "call.srt").read_text(encoding="utf-8").count("-->") >= 4
    assert (tmp_path / "call.vtt").exists() and (tmp_path / "call.ass").exists()
    assert json.loads((tmp_path / "call_segments.json").read_text(encoding="utf-8"))[0]["words"]


def test_rerun_adds_missing_vtt_and_karaoke_with_names(tmp_path, monkeypatch):
    out = tmp_path / "out" / "call"
    out.mkdir(parents=True)
    (out / "call.txt").write_text("Ana: hola mundo\n", encoding="utf-8")
    (out / "call.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nAna: hola mundo\n\n", encoding="utf-8")
    subs.save_segments([segment("hola mundo")], str(out / "call_segments.json"))
    (out / "speakers.json").write_text(json.dumps({"SPEAKER_00": "Ana"}))
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    monkeypatch.setattr(main, "transcribe", lambda *a, **k: pytest.fail("should reuse the transcript"))

    args = argparse.Namespace(output_dir=str(tmp_path / "out"), extract_audio=False, export_only=True, burn=False,
                              analyze=False, action_items=False, force=False, karaoke=True,
                              max_line_chars=None, max_lines=None)
    main.process_file(str(media), args)
    assert "Ana: hola mundo" in (out / "call.vtt").read_text(encoding="utf-8")
    assert (out / "call.ass").exists()
    assert "Ana: hola mundo" in (out / "call.srt").read_text(encoding="utf-8")  # untouched
    assert not list(out.glob("*.regen.*"))


def test_cli_validates_subtitle_options(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp4", "--max-line-chars", "5"])
    with pytest.raises(SystemExit):
        main.main()
    assert "--max-line-chars" in capsys.readouterr().err
