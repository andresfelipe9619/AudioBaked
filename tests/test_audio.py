"""Audio cleanup (--clean-audio)."""
import argparse
import os
import shutil
import subprocess

import pytest

from audiobaked import audio, main


def test_command_levels():
    cmd = audio.clean_command("in.mp4", "out.wav", "strong")
    assert cmd[cmd.index("-af") + 1] == audio.FILTERS["strong"] and cmd[-1] == "out.wav"
    assert "-vn" in cmd and cmd[cmd.index("-ar") + 1] == "16000"
    with pytest.raises(ValueError):
        audio.clean_command("a", "b", "extreme")


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
@pytest.mark.parametrize("level", ["light", "strong"])
def test_cleaned_keeps_name_and_duration(tmp_path, level):
    src = tmp_path / "noisy call.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=440:d=3", "-f", "lavfi", "-i",
                    "anoisesrc=d=3:a=0.05", "-filter_complex", "amix=inputs=2", "-c:a", "aac", str(src)],
                   check=True, capture_output=True)
    keep = tmp_path / "kept.wav"
    with audio.cleaned(str(src), level, keep_as=str(keep)) as path:
        assert os.path.basename(path) == "noisy call.wav"
        info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=sample_rate,channels:format=duration",
                               "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.split()
        assert info[0] == "16000,1" and abs(float(info[1]) - 3.0) < 0.1
        tmp = os.path.dirname(path)
    assert not os.path.exists(tmp) and keep.exists()


def test_process_file_transcribes_the_cleaned_audio(tmp_path, monkeypatch):
    import contextlib
    seen = {}

    @contextlib.contextmanager
    def fake_cleaned(src, level, keep_as=None):
        seen.update(src=src, level=level, keep_as=keep_as)
        yield "/tmp/x/call.wav"

    def fake_transcribe(path, *a, **k):
        seen["transcribed"] = path
        out = tmp_path / "out" / "call"
        (out / "call.txt").write_text("SPEAKER_00: hola\n")
        (out / "call.srt").write_text("1\n")
        return str(out / "call.srt"), str(out / "call.txt"), "SPEAKER_00: hola", "call"

    monkeypatch.setattr(main.audio_lib, "cleaned", fake_cleaned)
    monkeypatch.setattr(main, "transcribe", fake_transcribe)
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    args = argparse.Namespace(output_dir=str(tmp_path / "out"), extract_audio=False, export_only=True, burn=False,
                              analyze=False, action_items=False, force=False, clean_audio="strong", model="tiny", language=None,
                              keep_clean_audio=True)
    main.process_file(str(media), args)
    assert seen["src"] == str(media) and seen["level"] == "strong" and seen["transcribed"] == "/tmp/x/call.wav"
    assert seen["keep_as"].endswith(os.path.join("call", "call_clean.wav"))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_listen_copy(tmp_path):
    src = tmp_path / "talk.wav"
    subprocess.run(["ffmpeg", "-y", "-f", "lavfi", "-i", "sine=f=300:d=2", str(src)], check=True, capture_output=True)
    out = audio.listen_copy(str(src), str(tmp_path / "talk_listen.m4a"))
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,channels", "-of", "csv=p=0", out],
                           capture_output=True, text=True, check=True).stdout.strip()
    assert probe == "aac,1" and not os.path.exists(out + ".part.m4a")
