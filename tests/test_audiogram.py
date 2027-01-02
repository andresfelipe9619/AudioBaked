import json
import os
import shutil
import subprocess

import pytest

from audiobaked import audiogram
from audiobaked import main
from audiobaked import subtitles as subs
from tests.test_reels import FakeClient, base_args, prepared


def test_parse_spec():
    assert audiogram.parse_spec("best") == "best" and audiogram.parse_spec(" ALL ") == "all"
    assert audiogram.parse_spec("1:20-2:05, 90-100") == [(80.0, 125.0), (90.0, 100.0)]
    for bad in ("", "soon", "2:00-1:00", "0-11:00", "1:00"):
        with pytest.raises(ValueError):
            audiogram.parse_spec(bad)


def test_moments():
    assert audiogram.moments("all", [], 42.0) == [{"start": 0.0, "end": 42.0, "title": None}]
    assert audiogram.moments([(10, 60)], [], 30.0) == [{"start": 10, "end": 30.0, "title": None}]
    with pytest.raises(ValueError):
        audiogram.moments([(40, 50)], [], 30.0)
    saved = [{"start": 5, "end": 9, "title": "Hook"}]
    assert audiogram.moments("best", [], 30, pick=lambda: pytest.fail("reuse the saved clips"), saved_clips=saved) == [
        {"start": 5.0, "end": 9.0, "title": "Hook"}]


def test_filter_graph_and_title():
    graph = audiogram.filter_graph((1080, 1920), 12.5, "0xFFE500", audiogram.LAYOUT["vertical"], image=True)
    assert "showwaves=s=906x306" in graph and "t/12.500" in graph and "colorchannelmixer" in graph
    assert "{\\an8\\pos(540,154)" in audiogram.title_event("Hola {x}", (1080, 1920), 3)
    assert "Hola (x)" in audiogram.title_event("Hola {x}", (1080, 1920), 3)
    style = audiogram.style_for(subs.resolve_style("default"), "square")
    assert style["max_chars"] == 20 and style["margin"] == 0.13


def test_audiogram_step(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)
    rendered = []
    monkeypatch.setattr(main.audiogram_lib, "render", lambda *a, **k: rendered.append((a, k)))
    main.process_file(str(media), base_args(tmp_path, audiogram="0:10-0:30", audiogram_shape="vertical",
                                            audiogram_image=None, audiogram_color=None))
    data = json.loads((out / "talk_audiograms.json").read_text(encoding="utf-8"))
    assert data["spec"] == "0:10-0:30" and data["shape"] == "vertical"
    assert data["audiograms"] == [{"start": 10.0, "end": 30.0, "title": "talk",
                                   "file": os.path.join("talk_audiograms", "audiogram_01_vertical.mp4")}]
    args, kwargs = rendered[0]
    assert args[0] == str(media) and args[6] == "vertical" and args[4]["uppercase"]  # the vertical style by default

    # The same request again: nothing to redo (files must exist for that).
    (out / "talk_audiograms").mkdir(exist_ok=True)
    (out / "talk_audiograms" / "audiogram_01_vertical.mp4").write_bytes(b"x")
    main.process_file(str(media), base_args(tmp_path, audiogram="0:10-0:30", audiogram_shape="vertical"))
    assert len(rendered) == 1

    # Another shape: made again, and the old file (listed in the JSON) goes; other files stay.
    (out / "talk_audiograms" / "mine.mp4").write_bytes(b"x")
    main.process_file(str(media), base_args(tmp_path, audiogram="0:10-0:30", audiogram_shape="wide"))
    assert len(rendered) == 2 and not (out / "talk_audiograms" / "audiogram_01_vertical.mp4").exists()
    assert (out / "talk_audiograms" / "mine.mp4").exists()


def test_audiogram_best_reuses_or_asks(tmp_path, monkeypatch):
    out, media = prepared(tmp_path)
    client = FakeClient(lambda i, c: json.dumps({"clips": [{"start": "0:10", "end": "0:40", "title": "¡Lo mejor!"}]}))
    rendered = []
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: client)
    monkeypatch.setattr(main.audiogram_lib, "render", lambda *a, **k: rendered.append(a))
    paths = main.output_paths(str(out), "talk")
    assert main.audiogram_needs_ai(paths, base_args(tmp_path, audiogram="best"))
    main.process_file(str(media), base_args(tmp_path, audiogram="best", clips=1))
    assert len(client.calls) == 1 and rendered[0][7] == "¡Lo mejor!"
    assert "audiogram_01_lo-mejor.mp4" in json.loads((out / "talk_audiograms.json").read_text())["audiograms"][0]["file"]

    (out / "talk_clips.json").write_text(json.dumps({"clips": [{"start": 20, "end": 35, "title": "Saved"}]}))
    assert not main.audiogram_needs_ai(paths, base_args(tmp_path, audiogram="best"))
    (out / "talk_audiograms.json").unlink()  # so it's made again
    main.process_file(str(media), base_args(tmp_path, audiogram="best"))
    assert len(client.calls) == 1 and rendered[-1][7] == "Saved"


@pytest.mark.parametrize("argv, message", [
    (["--audiogram", "soon"], "--audiogram"),
    (["--audiogram", "all", "--audiogram-color", "red"], "Not a colour"),
    (["--audiogram", "all", "--audiogram-image", "missing.png"], "--audiogram-image"),
])
def test_cli_validation(monkeypatch, capsys, argv, message):
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp4"] + argv)
    with pytest.raises(SystemExit):
        main.main()
    assert message in capsys.readouterr().err


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_render_real(tmp_path):
    audio = tmp_path / "a.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=300:d=6", str(audio)], check=True, capture_output=True)
    segments = [{"start": 1.0, "end": 3.0, "text": "hola mundo", "speaker": None, "words": []}]
    cues = subs.build_cues(segments, 20, 2)
    out = tmp_path / "ag.mp4"
    style = audiogram.style_for(subs.resolve_style("vertical"), "square")
    audiogram.render(str(audio), 1.0, 4.0, cues, style, str(out), "square", title="Título")
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height:format=duration",
                            "-of", "json", str(out)], capture_output=True, text=True, check=True).stdout
    info = json.loads(probe)
    video = next(s for s in info["streams"] if s["codec_type"] == "video")
    assert (video["width"], video["height"]) == (1080, 1080) and abs(float(info["format"]["duration"]) - 3) < 0.2
    assert {s["codec_type"] for s in info["streams"]} == {"video", "audio"} and not (tmp_path / "ag.ass").exists()
