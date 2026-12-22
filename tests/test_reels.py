"""translate.py, reels.py (chapters, clips) and their main.py steps."""
import argparse
import json
import os
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from audiobaked import main
from audiobaked import reels
from audiobaked import subtitles as subs
from audiobaked import translate
class FakeClient:
    """Answers each request with fn(instructions, content)."""

    def __init__(self, fn):
        self.fn, self.calls = fn, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages):
        self.calls.append(messages)
        reply = self.fn(messages[0]["content"], messages[1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])


def segs(n=6, step=10.0, speaker="SPEAKER_00"):
    return [{"start": i * step, "end": i * step + step - 1, "text": f"frase número {i}", "speaker": speaker,
             "words": []} for i in range(n)]


# --- translate -------------------------------------------------------------

def test_parse_languages():
    assert translate.parse_languages(" en, pt-BR,en ,") == ["en", "pt-BR"]
    assert translate.parse_languages(None) == []
    with pytest.raises(ValueError):
        translate.parse_languages("english")


def echo_upper(instructions, content):
    items = json.loads(content)["items"]
    return "```json\n" + json.dumps({"items": [{"i": x["i"], "text": x["text"].upper()} for x in items]}) + "\n```"


def test_translate_keeps_timings_and_batches():
    client = FakeClient(echo_upper)
    out = translate.translate_segments(segs(5), "en", client, model="m", batch=2, log=lambda _: None)
    assert len(client.calls) == 3 and '"en"' in client.calls[0][0]["content"]
    assert [s["text"] for s in out] == [f"FRASE NÚMERO {i}" for i in range(5)]
    assert out[3]["start"] == 30 and out[3]["speaker"] == "SPEAKER_00" and out[3]["words"] == []


def test_translate_retries_missing_then_keeps_original():
    replies = iter([json.dumps({"items": [{"i": 0, "text": "one"}]}),    # 1 missing
                    "not json"])                                          # retry fails
    client = FakeClient(lambda i, c: next(replies))
    logs = []
    out = translate.translate_segments(segs(2), "en", client, model="m", log=logs.append)
    assert [s["text"] for s in out] == ["one", "frase número 1"]
    assert "1 line(s) could not be translated" in logs[-1]


# --- chapters --------------------------------------------------------------

def test_timestamps():
    assert reels.fmt_ts(65) == "1:05" and reels.fmt_ts(3725) == "1:02:05"
    assert reels.parse_ts("1:02:05") == 3725 and reels.parse_ts("[2:03]") == 123
    assert reels.parse_ts(42) == 42 and reels.parse_ts("abc") is None and reels.parse_ts("") is None


def test_timed_transcript_uses_names():
    text = reels.timed_transcript(segs(2), {"SPEAKER_00": "Ana"})
    assert text == "[0:00] Ana: frase número 0\n[0:10] Ana: frase número 1"


def test_normalize_chapters():
    raw = [{"start": "0:05", "title": "Intro"}, {"start": "2:00", "title": "Pricing"},
           {"start": "2:04", "title": "Too close"}, {"start": "1:00", "title": " Setup  "},
           {"start": "99:00", "title": "Past the end"}, {"start": "x", "title": "bad"}, {"start": "3:00"}]
    assert reels.normalize_chapters(raw, total=300) == [
        {"start": 0.0, "title": "Intro"}, {"start": 60.0, "title": "Setup"}, {"start": 120.0, "title": "Pricing"}]


def test_make_chapters_chunked():
    client = FakeClient(lambda i, c: json.dumps({"chapters": [{"start": c.split("]")[0][1:], "title": c[-3:]}]}))
    out = reels.make_chapters(segs(40, step=30), client, model="m", chunk_chars=1000, log=lambda _: None)
    assert len(client.calls) > 1 and out[0]["start"] == 0
    assert "part 2 of" in client.calls[1][0]["content"]
    assert reels.chapters_text(out).startswith("0:00 ")


# --- clips -----------------------------------------------------------------

def test_snap_clip():
    s = segs(10, step=10)   # segments [0,9], [10,19], ...
    assert reels.snap_clip(12, 31, s, 20, 60) == (10, 39)        # snapped to sentence edges
    assert reels.snap_clip(12, 14, s, 20, 60) == (10, 39)        # lengthened to the minimum (19 s < 20)
    assert reels.snap_clip(0, 95, s, 20, 30) == (0, 29)          # shortened to the maximum
    assert reels.snap_clip(30, 20, s, 20, 60) is None


def test_pick_clips_best_first_without_overlap():
    reply = {"clips": [
        {"start": "0:10", "end": "0:35", "title": "Good", "score": 7},
        {"start": "0:12", "end": "0:30", "title": "Overlaps", "score": 9},
        {"start": "1:00", "end": "1:20", "title": "Late", "score": "8"},
        {"start": "nope", "end": "1:00", "title": "Bad"},
    ]}
    clips = reels.pick_clips(segs(10), FakeClient(lambda i, c: json.dumps(reply)), model="m", count=2,
                             min_len=15, max_len=40)
    assert [(c["title"], c["start"], c["end"]) for c in clips] == [("Overlaps", 10, 29), ("Late", 60, 79)]


def test_slug():
    assert reels.slug("¡El precio, explicado!") == "el-precio-explicado"
    assert reels.slug("???") == "clip"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_cut_vertical_clip(tmp_path):
    video = tmp_path / "talk.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "testsrc=s=640x360:d=12", "-f", "lavfi", "-i",
                    "sine=d=12", "-shortest", "-c:v", "libx264", "-c:a", "aac", str(video)],
                   check=True, capture_output=True)
    assert main.has_video(str(video)) and main.video_size(str(video)) == (640, 360)
    seg = {"start": 4, "end": 8, "text": "hola mundo", "speaker": "A",
           "words": [{"word": "hola", "start": 4, "end": 5}, {"word": "mundo", "start": 5.5, "end": 7}]}
    cues = subs.build_cues([seg])
    out = reels.cut_clip(str(video), {"start": 3.0, "end": 9.0}, cues, subs.STYLES["vertical"],
                         str(tmp_path / "c.mp4"), (640, 360), vertical=True, karaoke=True)
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height:format=duration",
                            "-of", "json", out], capture_output=True, text=True, check=True).stdout
    info = json.loads(probe)
    assert {"width": 1080, "height": 1920} in [{k: s.get(k) for k in ("width", "height")} for s in info["streams"]]
    assert abs(float(info["format"]["duration"]) - 6.0) < 0.3
    assert not (tmp_path / "c.ass").exists()


# --- main.py wiring --------------------------------------------------------

def base_args(tmp_path, **kw):
    a = dict(output_dir=str(tmp_path / "out"), extract_audio=False, export_only=False, burn=False,
             analyze=False, action_items=False, force=False, karaoke=False, max_line_chars=None, max_lines=None,
             translate=None, chapters=False, clips=0, clip_min=20, clip_max=60, clip_vertical=False,
             subtitle_style=None, burn_language=None, analysis_model="m", chunk_chars=None)
    a.update(kw)
    return argparse.Namespace(**a)


def prepared(tmp_path, n=8):
    out = tmp_path / "out" / "talk"
    out.mkdir(parents=True)
    s = segs(n)
    (out / "talk.txt").write_text("".join(f"SPEAKER_00: {x['text']}\n" for x in s), encoding="utf-8")
    (out / "talk.srt").write_text("1\n", encoding="utf-8")
    subs.save_segments(s, str(out / "talk_segments.json"))
    (out / "speakers.json").write_text(json.dumps({"SPEAKER_00": "Ana"}))
    media = tmp_path / "talk.mp4"
    media.write_bytes(b"x")
    return out, media


def test_translate_and_chapters_steps(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)

    def reply(instructions, content):
        if "chapters" in instructions:
            return json.dumps({"chapters": [{"start": "0:00", "title": "Hola"}, {"start": "0:40", "title": "Fin"}]})
        return echo_upper(instructions, content)

    client = FakeClient(reply)
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: client)
    main.process_file(str(media), base_args(tmp_path, translate="en", chapters=True, export_only=True))
    assert (out / "talk.en.txt").read_text(encoding="utf-8").startswith("Ana: FRASE NÚMERO 0\n")
    assert "Ana: FRASE NÚMERO 0" in (out / "talk.en.vtt").read_text(encoding="utf-8")
    assert (out / "talk_chapters.txt").read_text(encoding="utf-8") == "0:00 Hola\n0:40 Fin\n"

    calls = len(client.calls)
    main.process_file(str(media), base_args(tmp_path, translate="en", chapters=True, export_only=True))
    assert len(client.calls) == calls  # both skipped on a re-run


def test_burn_language_uses_translation(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)
    subs.save_segments([{"start": 0, "end": 2, "text": "HELLO", "speaker": "Ana"}], str(out / "talk.en_segments.json"))
    burned = []
    monkeypatch.setattr(main, "burn_subtitles", lambda v, s, d=None: burned.append(open(s).read()))
    monkeypatch.setattr(main, "video_size", lambda p: (1920, 1080))
    main.process_file(str(media), base_args(tmp_path, burn=True, burn_language="en"))
    assert "Ana: HELLO" in burned[0]


def test_clips_step(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)
    client = FakeClient(lambda i, c: json.dumps({"clips": [{"start": "0:10", "end": "0:40", "title": "¡Lo mejor!"}]}))
    cut = []
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: client)
    monkeypatch.setattr(main, "has_video", lambda p: True)
    monkeypatch.setattr(main, "video_size", lambda p: (1920, 1080))
    monkeypatch.setattr(main.reels_lib, "cut_clip", lambda *a, **k: cut.append((a, k)))
    main.process_file(str(media), base_args(tmp_path, clips=2, clip_vertical=True))
    data = json.loads((out / "talk_clips.json").read_text(encoding="utf-8"))["clips"]
    assert data[0]["file"] == os.path.join("talk_clips", "clip_01_lo-mejor.mp4")
    (args, kwargs) = cut[0]
    assert args[3]["uppercase"] and kwargs["vertical"]          # vertical style picked automatically

    main.process_file(str(media), base_args(tmp_path, clips=2, export_only=True))  # export-only: no clips
    assert len(cut) == 1


def test_steps_need_segments(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)
    printed = []
    monkeypatch.setattr(main, "console", SimpleNamespace(print=lambda *a, **k: printed.append(" ".join(map(str, a)))))
    os.remove(out / "talk_segments.json")
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: pytest.fail("no request expected"))
    main.process_file(str(media), base_args(tmp_path, translate="en", chapters=True, export_only=True))
    assert sum("re-run with --force" in p for p in printed) == 2


@pytest.mark.parametrize("argv, message", [
    (["--translate", "english"], "Not a language code"),
    (["--translate", "en", "--burn-language", "fr"], "--burn-language"),
    (["--clips", "50"], "--clips"),
    (["--clip-min", "90", "--clip-max", "30"], "--clip-min"),
])
def test_cli_validation(monkeypatch, capsys, argv, message):
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp4"] + argv)
    with pytest.raises(SystemExit):
        main.main()
    assert message in capsys.readouterr().err
