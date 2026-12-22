"""costs.py and the --estimate / --max-cost guard in main.py."""
import argparse
import json
from types import SimpleNamespace

import pytest

from audiobaked import analysis
from audiobaked import costs
from audiobaked import main
from audiobaked import subtitles as subs
@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for var in ("AUDIOBAKED_PRICE_IN", "AUDIOBAKED_PRICE_OUT", "OPENAI_BASE_URL", "AUDIOBAKED_CHUNK_CHARS"):
        monkeypatch.delenv(var, raising=False)
    costs.reset()
    yield
    costs.reset()


def test_price_lookup(monkeypatch):
    assert costs.price("gpt-4o-mini-2024-07-18") == (0.15, 0.60)   # longest prefix wins over gpt-4o
    assert costs.price("gpt-5-mini") == (0.25, 2.00)
    assert costs.price("llama3.1") is None
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert costs.price("gpt-4o") is None                            # another provider
    monkeypatch.setenv("AUDIOBAKED_PRICE_IN", "1")
    monkeypatch.setenv("AUDIOBAKED_PRICE_OUT", "2")
    assert costs.price("llama3.1") == (1.0, 2.0)


def test_cost_and_reasoning_factor():
    assert costs.cost("gpt-4o-mini", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert costs.cost("o4-mini", 1_000_000, 1_000_000) == pytest.approx(1.10 + 3 * 4.40)
    assert costs.cost("o4-mini", 1_000_000, 1_000_000, reasoning=False) == pytest.approx(5.50)
    assert costs.cost("mystery", 10, 10) is None
    assert costs.fmt_usd(0.0042) == "$0.0042" and costs.fmt_usd(1.5) == "$1.50" and costs.fmt_usd(None) == "unknown price"


def test_plan_scales_with_chunks():
    short = "SPEAKER_00: hola\n" * 50
    long = "SPEAKER_00: " + "palabra " * 12 + "\n"
    long = long * 2000                        # ~200k characters
    one = costs.estimate(short, "gpt-4o-mini", ["analysis", "action_items"])
    many = costs.estimate(long, "gpt-4o-mini", ["analysis", "action_items", "chapters", "clips"], chunk_chars=20_000)
    assert one["requests"] == 2
    steps = {r["step"]: r for r in many["rows"]}
    assert steps["analysis"]["requests"] > 10 and steps["chapters"]["requests"] == steps["clips"]["requests"]
    assert many["usd"] > one["usd"] > 0
    tr = costs.estimate(long, "gpt-4o-mini", ["translate"], languages=2)["rows"][0]
    assert tr["step"] == "translation ×2" and tr["output"] > 0
    assert costs.describe(one)[-1].startswith("total: ~")


def test_record_usage_through_chat():
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
                               usage=SimpleNamespace(prompt_tokens=120, completion_tokens=30))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **k: response)))
    analysis.chat(client, "m", "i", "c")
    analysis.chat(client, "m", "i", "c")
    assert costs.USAGE == {"requests": 2, "input": 240, "output": 60}


def make_run(tmp_path):
    out = tmp_path / "out" / "call"
    out.mkdir(parents=True)
    (out / "call.txt").write_text("SPEAKER_00: hola mundo\n", encoding="utf-8")
    (out / "call.srt").write_text("1\n", encoding="utf-8")
    subs.save_segments([{"start": 0, "end": 1, "text": "hola mundo", "speaker": "SPEAKER_00"}],
                       str(out / "call_segments.json"))
    media = tmp_path / "call.mp3"
    media.write_bytes(b"x")
    return out, media


def args_for(tmp_path, **kw):
    a = dict(output_dir=str(tmp_path / "out"), extract_audio=False, export_only=True, burn=False, analyze=True,
             action_items=True, force=False, chapters=False, clips=0, translate=None, guess_speaker_names=False,
             analysis_model="gpt-4o-mini", chunk_chars=None, estimate=False, max_cost=None)
    a.update(kw)
    return argparse.Namespace(**a)


@pytest.fixture
def ai(monkeypatch):
    printed, ran = [], []
    monkeypatch.setattr(main, "console", SimpleNamespace(print=lambda *a, **k: printed.append(" ".join(map(str, a)))))
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "analyze_transcript", lambda *a, **k: ran.append("analysis"))
    monkeypatch.setattr(main, "extract_action_items", lambda *a, **k: ran.append("actions"))
    return printed, ran


def test_estimate_only_makes_no_requests(tmp_path, ai):
    printed, ran = ai
    _, media = make_run(tmp_path)
    main.process_file(str(media), args_for(tmp_path, estimate=True))
    assert ran == []
    assert any("Estimated AI cost" in p for p in printed) and any("--estimate" in p for p in printed)


def test_max_cost(tmp_path, ai):
    printed, ran = ai
    _, media = make_run(tmp_path)
    main.process_file(str(media), args_for(tmp_path, max_cost=0.0000001))
    assert ran == [] and any("over --max-cost" in p for p in printed)
    main.process_file(str(media), args_for(tmp_path, max_cost=1.0))
    assert ran == ["analysis", "actions"]


def test_finished_steps_are_not_estimated(tmp_path, ai):
    printed, ran = ai
    out, media = make_run(tmp_path)
    (out / "call_analysis.md").write_text("done")
    (out / "call_actions.json").write_text("{}")
    main.process_file(str(media), args_for(tmp_path))
    assert not any("Estimated AI cost" in p for p in printed)


def test_usage_report(tmp_path, ai, monkeypatch):
    printed, _ = ai
    _, media = make_run(tmp_path)

    def fake_analysis(*a, **k):
        costs.USAGE.update(requests=1, input=1000, output=200)

    monkeypatch.setattr(main, "analyze_transcript", fake_analysis)
    main.process_file(str(media), args_for(tmp_path, action_items=False))
    assert any("AI usage: 1 request(s), 1,000 in / 200 out tokens" in p for p in printed)
    assert costs.USAGE["requests"] == 0
