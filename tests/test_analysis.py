"""Tests for analysis.py. No network: a fake client records every request."""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from audiobaked import analysis  # noqa: E402


class FakeClient:
    def __init__(self, reply=lambda messages: "ok"):
        self.calls = []
        self.reply = reply
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages):
        self.calls.append(messages)
        content = self.reply(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def transcript(lines, width=60):
    return "\n".join(f"SPEAKER_0{i % 2}: line {i} " + "x" * width for i in range(lines))


# --- chunk_text ------------------------------------------------------------

def test_chunks_respect_limit_and_keep_all_lines():
    text = transcript(200)
    chunks = analysis.chunk_text(text, 2_000)
    assert len(chunks) > 1
    assert all(len(c) <= 2_000 for c in chunks)
    assert "\n".join(chunks) == text  # nothing lost, nothing reordered


def test_short_text_is_one_chunk():
    assert analysis.chunk_text("SPEAKER_00: hi\nSPEAKER_01: hello", 5_000) == ["SPEAKER_00: hi\nSPEAKER_01: hello"]


def test_long_line_is_split_at_sentences():
    line = " ".join(f"Sentence number {i} is here." for i in range(300))  # one paragraph, ~8k chars
    chunks = analysis.chunk_text(line, 1_000)
    assert len(chunks) > 1
    assert all(len(c) <= 1_000 for c in chunks)
    assert all(c.endswith(".") for c in chunks)
    assert " ".join(chunks) == line


def test_line_without_sentence_breaks_is_hard_wrapped():
    line = "a" * 3_500
    chunks = analysis.chunk_text(line, 1_000)
    assert [len(c) for c in chunks] == [1_000, 1_000, 1_000, 500]


def test_chunk_size_has_a_floor():
    chunks = analysis.chunk_text(transcript(50), 10)
    assert all(len(c) <= analysis.MIN_CHUNK_CHARS for c in chunks)


# --- analyze ---------------------------------------------------------------

def test_short_transcript_is_one_request_with_full_text():
    client = FakeClient(lambda m: "REPORT")
    text = transcript(100)  # ~7k chars: used to be cut at 8,000, now sent whole
    result, notes = analysis.analyze(text, client, "m", "SYSTEM", chunk_chars=50_000, log=lambda _: None)
    assert (result, notes) == ("REPORT", None)
    assert len(client.calls) == 1
    assert client.calls[0][0] == {"role": "developer", "content": "SYSTEM"}
    assert text in client.calls[0][1]["content"]


def test_long_transcript_is_mapped_then_reduced():
    def reply(messages):
        user = messages[1]["content"]
        if user.startswith("Transcript part"):
            return f"notes for {user.split(':')[0]}"
        return "FINAL"

    client = FakeClient(reply)
    text = transcript(400)  # ~30k chars
    result, notes = analysis.analyze(text, client, "m", "Find action items.", chunk_chars=5_000, log=lambda _: None)

    n_chunks = len(analysis.chunk_text(text, 5_000))
    assert result == "FINAL"
    assert len(client.calls) == n_chunks + 1
    # Map prompts carry the user's instructions and cover the whole transcript.
    for messages in client.calls[:-1]:
        assert "Find action items." in messages[0]["content"]
    mapped = "\n".join(m[1]["content"].split("\n\n", 1)[1] for m in client.calls[:-1])
    assert mapped == text
    # The final request uses the system prompt and every chunk's notes, in order.
    final = client.calls[-1]
    assert final[0]["content"] == "Find action items."
    positions = [final[1]["content"].index(f"## Part {i} of {n_chunks}") for i in range(1, n_chunks + 1)]
    assert positions == sorted(positions)
    assert notes.count("## Part") == n_chunks


def test_notes_too_long_are_merged_before_the_final_report():
    def reply(messages):
        user = messages[1]["content"]
        if user.startswith("Transcript part"):
            return "n" * 1_500  # verbose notes: all of them won't fit in one request
        if messages[0]["content"] == analysis.MERGE_PROMPT:
            return "merged"
        return "FINAL"

    client = FakeClient(reply)
    result, _ = analysis.analyze(transcript(400), client, "m", "SYS", chunk_chars=4_000, log=lambda _: None)
    assert result == "FINAL"
    merge_calls = [c for c in client.calls if c[0]["content"] == analysis.MERGE_PROMPT]
    assert merge_calls
    assert len(client.calls[-1][1]["content"]) < 4_000 + 500


def test_empty_transcript_raises():
    with pytest.raises(ValueError):
        analysis.analyze("  \n ", FakeClient(), "m", "SYS", log=lambda _: None)


def test_chunk_size_from_env(monkeypatch):
    monkeypatch.setenv("AUDIOBAKED_CHUNK_CHARS", "3000")
    assert analysis.default_chunk_chars() == 3000
    monkeypatch.delenv("AUDIOBAKED_CHUNK_CHARS")
    assert analysis.default_chunk_chars() == analysis.DEFAULT_CHUNK_CHARS


# --- model and provider ----------------------------------------------------

@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("AUDIOBAKED_ANALYSIS_MODEL", "OPENAI_BASE_URL", "AUDIOBAKED_CHUNK_CHARS"):
        monkeypatch.delenv(name, raising=False)


class ModelRecordingClient(FakeClient):
    def _create(self, model, messages):
        self.models = getattr(self, "models", []) + [model]
        return super()._create(model, messages)


def test_default_model_and_env_override(monkeypatch):
    assert analysis.default_model() == analysis.DEFAULT_MODEL == "o4-mini"
    monkeypatch.setenv("AUDIOBAKED_ANALYSIS_MODEL", "gpt-5-mini")
    assert analysis.default_model() == "gpt-5-mini"


def test_explicit_model_wins_over_env(monkeypatch):
    monkeypatch.setenv("AUDIOBAKED_ANALYSIS_MODEL", "from-env")
    client = ModelRecordingClient()
    analysis.analyze("SPEAKER_00: hi", client, model="from-flag", system_prompt="S", log=lambda _: None)
    assert client.models == ["from-flag"]
    client = ModelRecordingClient()
    analysis.analyze("SPEAKER_00: hi", client, system_prompt="S", log=lambda _: None)
    assert client.models == ["from-env"]


def test_every_chunk_request_uses_the_chosen_model():
    client = ModelRecordingClient()
    analysis.analyze(transcript(400), client, model="m1", system_prompt="S", chunk_chars=5_000, log=lambda _: None)
    assert len(client.models) > 2 and set(client.models) == {"m1"}


def test_instructions_role_follows_base_url(monkeypatch):
    client = FakeClient()
    analysis.analyze("SPEAKER_00: hi", client, model="m", system_prompt="S", log=lambda _: None)
    assert client.calls[-1][0]["role"] == "developer"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    analysis.analyze("SPEAKER_00: hi", client, model="m", system_prompt="S", log=lambda _: None)
    assert client.calls[-1][0]["role"] == "system"
