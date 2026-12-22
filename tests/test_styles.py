"""Subtitle styles for burn-in."""
import argparse
import json

import pytest

from audiobaked import main
from audiobaked import subtitles as subs
def test_ass_color():
    assert subs.ass_color("#FFE500") == "&H0000E5FF"
    assert subs.ass_color("112233", alpha=0x80) == "&H80332211"
    with pytest.raises(ValueError):
        subs.ass_color("yellow")


def test_resolve_style_and_overrides():
    st = subs.resolve_style("vertical", font="Montserrat", color=None)
    assert st["font"] == "Montserrat" and st["uppercase"] and not st["labels"]
    assert st["color"] == "#FFFFFF"  # None doesn't override
    for bad in ({"name": "neon"}, {"position": "left"}, {"highlight": "#12"}):
        name = bad.pop("name", "default")
        with pytest.raises(ValueError):
            subs.resolve_style(name, **bad)


def test_header_scales_with_the_video():
    small = subs.ass_header(subs.STYLES["default"], (1280, 720))
    tall = subs.ass_header(subs.STYLES["vertical"], (1080, 1920))
    assert "PlayResX: 1280\nPlayResY: 720" in small
    assert "Style: Default,Arial,40," in small                 # 0.055 * 720
    assert "Style: Default,Arial,88," in tall and ",2,54,54,422,1" in tall  # bottom, 22% up
    boxed = subs.ass_header(subs.STYLES["boxed"], (1920, 1080))
    assert ",3," in boxed.split("Style: Default,")[1]         # BorderStyle 3 = box


def segment(text, speaker="SPEAKER_00", start=0.0):
    ws = [{"word": w, "start": start + i * 0.4, "end": start + i * 0.4 + 0.3} for i, w in enumerate(text.split())]
    return {"start": ws[0]["start"], "end": ws[-1]["end"], "text": text, "speaker": speaker, "words": ws}


def test_to_ass_labels_uppercase_and_offset():
    cues = subs.rename_speakers(subs.build_cues([segment("hola mundo"), segment("adiós", start=10)]),
                                {"SPEAKER_00": "Ana"})
    plain = subs.to_ass(cues, subs.STYLES["default"], karaoke=False, labels=True)
    assert "Default,,0,0,0,,Ana: hola mundo" in plain
    loud = subs.to_ass(cues, subs.STYLES["vertical"], karaoke=True, labels=False, offset=9.5)
    events = [l for l in loud.splitlines() if l.startswith("Dialogue")]
    assert len(events) == 1 and events[0].startswith("Dialogue: 0,0:00:00.50,") and "ADIÓS" in events[0]


def test_untimed_long_segment_is_split_by_estimate():
    text = " ".join(["palabra"] * 40)
    cues = subs.build_cues([{"start": 0, "end": 20, "text": text, "speaker": "X"}], max_chars=30)
    assert len(cues) > 3 and all(c["words"] == [] for c in cues)
    assert cues[0]["start"] == 0 and cues[-1]["end"] == 20
    assert all(a["end"] <= b["start"] + 1e-9 for a, b in zip(cues, cues[1:]))


def test_burn_styled_uses_segments_names_and_style(tmp_path, monkeypatch):
    out = tmp_path / "call"
    out.mkdir()
    subs.save_segments([segment("hola mundo")], str(out / "call_segments.json"))
    (out / "speakers.json").write_text(json.dumps({"SPEAKER_00": "Ana"}))
    burned = []
    monkeypatch.setattr(main, "burn_subtitles", lambda v, s, d=None: burned.append(s))
    monkeypatch.setattr(main, "video_size", lambda p: (1080, 1920))
    args = argparse.Namespace(subtitle_style="boxed", font=None, font_size=54, subtitle_color="#00FF00",
                              highlight_color=None, subtitle_position="top", speaker_labels=None,
                              karaoke=False, max_line_chars=None, max_lines=None)
    main.burn_styled("v.mp4", main.output_paths(str(out), "call"), str(out), args)
    ass = (out / "call_burn.ass").read_text(encoding="utf-8")
    assert burned == [str(out / "call_burn.ass")]
    assert "Style: Default,Arial,96,&H0000FF00" in ass and ",8,54,54," in ass   # 54px@1080 -> 96px@1920, top
    assert "Ana: hola mundo" in ass


def test_burn_styled_falls_back_without_segments(tmp_path, monkeypatch):
    burned = []
    monkeypatch.setattr(main, "burn_subtitles", lambda v, s, d=None: burned.append(s))
    main.burn_styled("v.mp4", main.output_paths(str(tmp_path), "call"), str(tmp_path), argparse.Namespace())
    assert burned == [str(tmp_path / "call.srt")]


def test_video_size(tmp_path):
    assert main.video_size(str(tmp_path / "missing.mp4")) == (1920, 1080)


def test_cli_rejects_bad_colour(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["main.py", "x.mp4", "--subtitle-color", "red"])
    with pytest.raises(SystemExit):
        main.main()
    assert "Not a colour" in capsys.readouterr().err
