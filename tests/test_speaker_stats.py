import csv

from audiobaked import speaker_stats


SEGMENTS = [
    {"start": 0.0, "end": 10.0, "text": "hola a todos", "speaker": "SPEAKER_00"},
    {"start": 10.5, "end": 20.0, "text": "seguimos", "speaker": "SPEAKER_00"},  # same turn
    {"start": 20.0, "end": 25.0, "text": "vale", "speaker": "SPEAKER_01"},
    {"start": 25.0, "end": 26.0, "text": "  ", "speaker": "SPEAKER_01"},  # empty: ignored
    {"start": 26.0, "end": 30.0, "text": "y una cosa más", "speaker": "SPEAKER_00"},
]


def test_compute():
    stats = speaker_stats.compute(SEGMENTS, {"SPEAKER_00": "Ana"})
    ana, other = stats
    assert ana["speaker"] == "Ana" and ana["label"] == "SPEAKER_00"
    assert ana["talk_seconds"] == 23.5 and ana["turns"] == 2 and ana["words"] == 8
    assert ana["longest_turn_seconds"] == 20.0 and ana["longest_turn_start"] == 0.0  # pause inside the turn counts
    assert other == dict(other, speaker="SPEAKER_01", talk_seconds=5.0, turns=1, longest_turn_start=20.0)
    assert ana["share_percent"] + other["share_percent"] == 100.0 and ana["share_percent"] == 82.5
    assert ana["words_per_minute"] == round(8 / (23.5 / 60))
    assert other["words_per_minute"] is None  # under 6 seconds of talk: too short to say


def test_no_diarization_means_no_stats():
    assert speaker_stats.compute([{"start": 0, "end": 3, "text": "hi", "speaker": None},
                                  {"start": 3, "end": 4, "text": "yo", "speaker": "SPEAKER_UNKNOWN"}]) == []
    assert speaker_stats.compute([]) == []


def test_summary_and_csv(tmp_path):
    stats = speaker_stats.compute(SEGMENTS, {"SPEAKER_00": "Andrés"})
    text = speaker_stats.summary(stats)
    assert text.splitlines()[0] == "- Andrés: 82.5% of talk time (0:24), 2 turns, longest 0:20 at 0:00"
    assert "1 turn," in text.splitlines()[1]
    path = speaker_stats.write_csv(stats, str(tmp_path / "call_speakers.csv"))
    raw = open(path, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM for Excel
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    assert rows[0]["speaker"] == "Andrés" and rows[0]["turns"] == "2" and list(rows[0])[:2] == ["speaker", "label"]
    assert speaker_stats.fmt_duration(3725) == "1:02:05"
