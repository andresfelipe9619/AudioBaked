"""actions.py: structured action items, and the main.py step that writes them."""
import argparse
import csv
import json
from types import SimpleNamespace

import pytest

from audiobaked import actions
class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies) if isinstance(replies, list) else None
        self.reply = replies
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, model, messages):
        self.calls.append((model, messages))
        content = self.replies.pop(0) if self.replies is not None else self.reply
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


def test_parse_object_list_and_junk():
    reply = '''Here you go:
```json
{"action_items": [
  {"task": " Enviar la propuesta ", "owner": "Ana", "due": "viernes", "priority": "HIGH", "notes": null},
  {"task": "", "owner": "Luis"},
  {"task": "Revisar el presupuesto", "owner": "null", "due": "N/A", "priority": "urgent"},
  "not an object"
]}
```'''
    assert actions.parse_items(reply) == [
        {"task": "Enviar la propuesta", "owner": "Ana", "due": "viernes", "priority": "high", "notes": None},
        {"task": "Revisar el presupuesto", "owner": None, "due": None, "priority": None, "notes": None},
    ]
    assert actions.parse_items('[{"task": "Call the bank"}]')[0]["task"] == "Call the bank"
    assert actions.parse_items("No action items.") == []
    assert actions.parse_items('{"action_items": "oops"}') == []
    assert actions.parse_items("{broken json") == []


def test_merge_drops_duplicates_and_fills_gaps():
    a = [{"task": "Send the proposal", "owner": "Ana", "due": None, "priority": None, "notes": None}]
    b = [{"task": "send the proposal!", "owner": None, "due": "Friday", "priority": "high", "notes": None},
         {"task": "Book the room", "owner": None, "due": None, "priority": None, "notes": None}]
    assert actions.merge_items([a, b]) == [
        {"task": "Send the proposal", "owner": "Ana", "due": "Friday", "priority": "high", "notes": None},
        {"task": "Book the room", "owner": None, "due": None, "priority": None, "notes": None},
    ]


def test_extract_short_transcript_is_one_request():
    client = FakeClient('{"action_items": [{"task": "Send the proposal", "owner": "Ana"}]}')
    items = actions.extract("Ana: I'll send the proposal.", client, model="m", log=lambda _: None)
    assert [i["task"] for i in items] == ["Send the proposal"]
    model, messages = client.calls[0]
    assert model == "m" and messages[0]["content"] == actions.PROMPT
    assert messages[1]["content"].startswith("Transcript:\n\nAna:")


def test_extract_long_transcript_covers_every_chunk():
    text = "\n".join(f"SPEAKER_00: line {i} " + "x" * 80 for i in range(300))
    replies = [json.dumps({"action_items": [{"task": f"Task {i}"}, {"task": "Shared task"}]}) for i in range(10)]
    client = FakeClient(replies)
    items = actions.extract(text, client, model="m", chunk_chars=5_000, log=lambda _: None)
    n = len(client.calls)
    assert n > 1
    assert [i["task"] for i in items] == ["Task 0", "Shared task"] + [f"Task {i}" for i in range(1, n)]
    assert client.calls[1][1][1]["content"].startswith(f"Transcript part 2 of {n}:")


def test_extract_empty_transcript():
    with pytest.raises(ValueError):
        actions.extract("   ", FakeClient("{}"), model="m")


def test_writers(tmp_path):
    items = [{"task": "Llamar a María", "owner": "Ana", "due": "lunes", "priority": None, "notes": "sobre el, \"contrato\""}]
    json_path = actions.write_json(items, str(tmp_path / "a.json"))
    assert json.loads(open(json_path, encoding="utf-8").read()) == {"action_items": items}
    csv_path = actions.write_csv(items, str(tmp_path / "a.csv"))
    raw = open(csv_path, "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")  # BOM for Excel
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8-sig", newline="")))
    assert rows == [{"task": "Llamar a María", "owner": "Ana", "due": "lunes", "priority": "", "notes": 'sobre el, "contrato"'}]


def test_main_writes_both_files(monkeypatch, tmp_path):
    from audiobaked import main
    client = FakeClient('{"action_items": [{"task": "Send the proposal", "owner": "Ana", "due": "Friday"}]}')
    monkeypatch.setattr(main, "OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "get_client", lambda: client)
    items = main.extract_action_items("Ana: I'll send it Friday.", "call", str(tmp_path),
                                      argparse.Namespace(analysis_model="m", chunk_chars=None))
    assert items[0]["owner"] == "Ana"
    assert json.loads((tmp_path / "call_actions.json").read_text())["action_items"][0]["due"] == "Friday"
    assert (tmp_path / "call_actions.csv").exists()


def test_main_skips_without_key(monkeypatch, tmp_path):
    from audiobaked import main
    monkeypatch.setattr(main, "OPENAI_API_KEY", None)
    assert main.extract_action_items("x", "call", str(tmp_path)) is None
    assert not list(tmp_path.iterdir())
