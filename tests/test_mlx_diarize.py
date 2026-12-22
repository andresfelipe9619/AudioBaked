"""Diarization for transcribe_mlx.py (pyannote, without WhisperX)."""
import json
import sys
import types
from types import SimpleNamespace

import pytest

from audiobaked import diarize, transcribe_mlx


def test_assign_speakers_by_overlap_and_order():
    segments = [{"start": 0, "end": 4, "text": "a"}, {"start": 4, "end": 9, "text": "b"},
                {"start": 9, "end": 10, "text": "c"}, {"start": 20, "end": 21, "text": "d"}]
    turns = [(0, 3.5, "SPEAKER_07"), (3.5, 9.2, "SPEAKER_02"), (9.2, 12, "SPEAKER_07")]
    out = diarize.assign_speakers(segments, turns)
    # first voice heard becomes SPEAKER_00; c overlaps 07 most (0.8 s vs 0.2 s); d is nearest to 07
    assert [s["speaker"] for s in out] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_00"]
    assert segments[0].get("speaker") is None  # input untouched
    assert diarize.assign_speakers(segments[:1], [])[0]["speaker"] == "SPEAKER_UNKNOWN"


def test_speaker_turns_handles_both_pyannote_versions():
    class Annotation:
        def itertracks(self, yield_label):
            yield SimpleNamespace(start=0.0, end=1.5), None, "SPEAKER_00"

    seen = {}

    def pipeline(path, **hints):
        seen.update(hints)
        return SimpleNamespace(speaker_diarization=Annotation())  # pyannote 4

    assert diarize.speaker_turns(pipeline, "a.wav", num_speakers=2, min_speakers=None) == [(0.0, 1.5, "SPEAKER_00")]
    assert seen == {"num_speakers": 2}
    assert diarize.speaker_turns(lambda p: Annotation(), "a.wav") == [(0.0, 1.5, "SPEAKER_00")]  # pyannote 3


def test_load_pipeline_falls_back(monkeypatch):
    calls = []

    class Pipeline:
        @staticmethod
        def from_pretrained(name, **kw):
            calls.append((name, list(kw)))
            if "token" in kw:
                raise TypeError("old pyannote")
            if name.endswith("community-1"):
                raise OSError("not found")
            return SimpleNamespace(to=lambda device: calls.append(("to", str(device))))

    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda d: d
    monkeypatch.setitem(sys.modules, "pyannote", types.ModuleType("pyannote"))
    monkeypatch.setitem(sys.modules, "pyannote.audio", types.SimpleNamespace(Pipeline=Pipeline))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    diarize.load_pipeline("hf_x", device="cpu")
    assert calls[-2:] == [("pyannote/speaker-diarization-3.1", ["use_auth_token"]), ("to", "cpu")]


def test_mlx_transcribe_with_speakers(tmp_path, monkeypatch):
    fake = types.ModuleType("mlx_whisper")
    fake.transcribe = lambda path, **kw: {"segments": [{"start": 0, "end": 2, "text": " Hola."},
                                                       {"start": 2, "end": 4, "text": " "},
                                                       {"start": 4, "end": 6, "text": " Buenas."}]}
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    hints = {}

    def fake_diarized(path, segments, h):
        hints.update(h)
        return [dict(s, speaker=f"SPEAKER_0{i}") for i, s in enumerate(segments)]

    monkeypatch.setattr(transcribe_mlx, "diarized", fake_diarized)
    txt = transcribe_mlx.transcribe(str(tmp_path / "call.m4a"), str(tmp_path), {"language": "es"}, {"num_speakers": 2})
    assert open(txt, encoding="utf-8").read() == "SPEAKER_00: Hola.\nSPEAKER_01: Buenas.\n"
    assert "SPEAKER_01: Buenas." in (tmp_path / "call" / "call.srt").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "call" / "call_segments.json").read_text())[1]["speaker"] == "SPEAKER_01"
    assert hints == {"num_speakers": 2}

    plain = transcribe_mlx.transcribe(str(tmp_path / "solo.m4a"), str(tmp_path), {"language": "es"})
    assert open(plain, encoding="utf-8").read() == "Hola.\nBuenas.\n"   # unchanged without --diarize


def test_mlx_cli_checks(monkeypatch, capsys):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for argv, message in ((["a.m4a", "--diarize"], "needs HF_TOKEN"), (["a.m4a", "--num-speakers", "2"], "need --diarize")):
        monkeypatch.setattr("sys.argv", ["transcribe_mlx.py"] + argv)
        with pytest.raises(SystemExit):
            transcribe_mlx.main()
        assert message in capsys.readouterr().err
    assert transcribe_mlx.speaker_hints(SimpleNamespace(diarize=True, num_speakers=None, min_speakers=2,
                                                        max_speakers=4)) == {"min_speakers": 2, "max_speakers": 4}
