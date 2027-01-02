"""ask.py: search and answer across transcripts."""
import json
from types import SimpleNamespace

from audiobaked import ask
from audiobaked import subtitles as subs
def recording(root, name, lines, timed=True, speakers=None, title=None):
    folder = root / name
    folder.mkdir(parents=True)
    (folder / f"{name}.txt").write_text("".join(f"SPEAKER_00: {l}\n" for l in lines), encoding="utf-8")
    if timed:
        subs.save_segments([{"start": i * 30.0, "end": i * 30 + 29, "text": l, "speaker": "SPEAKER_00"}
                            for i, l in enumerate(lines)], str(folder / f"{name}_segments.json"))
    if speakers:
        (folder / "speakers.json").write_text(json.dumps(speakers))
    if title:
        (folder / "source.json").write_text(json.dumps({"title": title}))


def test_fold_and_terms():
    assert ask.fold("Presupuesto ÁRBOL niño") == "presupuesto arbol nino"
    assert ask.terms("¿Qué dijo el cliente sobre el presupuesto?") == ["dijo", "cliente", "sobre", "presupuesto"]


def test_find_and_passages(tmp_path):
    recording(tmp_path, "call", ["hola"] * 3, speakers={"SPEAKER_00": "Ana"}, title="Kickoff")
    recording(tmp_path, "notes", ["x" * 400, "y" * 400, "z" * 400], timed=False)
    (tmp_path / "empty").mkdir()
    recs = ask.find_recordings(str(tmp_path))
    assert [r["name"] for r in recs] == ["call", "notes"] and recs[0]["title"] == "Kickoff"
    items = ask.passages(recs)
    assert items[0]["text"].startswith("Ana: hola") and items[0]["time"] == 0.0
    notes = [p for p in items if p["recording"] == "notes"]
    assert len(notes) == 2 and notes[0]["time"] is None
    assert notes[0]["text"].split("\n")[-1] == notes[1]["text"].split("\n")[0]   # one line of overlap
    assert ask.find_recordings(str(tmp_path / "missing")) == []


def test_search_ranks_and_accents(tmp_path):
    recording(tmp_path, "a", ["hablamos del clima"] + ["relleno sin nada"] * 30)
    recording(tmp_path, "b", ["el PRESUPÚESTO es de diez mil dólares"] + ["relleno sin nada"] * 30)
    items = ask.passages(ask.find_recordings(str(tmp_path)))
    hits = ask.search("¿Cuál es el presupuesto?", items)
    assert hits[0]["recording"] == "b" and hits[0]["time"] == 0.0
    assert ask.search("presupuesto", items, top=1)[0]["score"] > 0
    assert ask.search("budget", items) == []
    assert ask.search("budget", items, extra_terms=["presupuesto"])[0]["recording"] == "b"


def test_ask_with_ai(tmp_path):
    recording(tmp_path, "client_call", ["the budget is ten thousand", "we talked about the weather"])
    calls = []

    def create(model, messages):
        calls.append(messages)
        content = '{"keywords": ["budget", "precio"]}' if len(calls) == 1 else "Ten thousand [1]."
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = ask.ask("How much money?", str(tmp_path), client, "m")
    assert result["answer"] == "Ten thousand [1]." and result["terms"] == ["budget", "precio"]
    assert "[1] client_call @ 0:00" in calls[1][1]["content"]
    assert ask.ask("weather", str(tmp_path), recording="nope")["recordings"] == 0


def test_ask_without_ai(tmp_path):
    recording(tmp_path, "call", ["the budget is ten thousand"])
    result = ask.ask("budget", str(tmp_path))
    assert result["answer"] is None and result["sources"][0]["recording"] == "call"


def _client(reply, calls):
    def create(model, messages):
        calls.append(messages)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=reply))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_one_recording_is_read_whole(tmp_path, monkeypatch):
    lines = [f"line number {i} about topic {i}" + " filler" * 100 for i in range(6)]
    recording(tmp_path, "call", lines, speakers={"SPEAKER_00": "Ana"})
    recording(tmp_path, "other", ["unrelated"])
    calls = []
    result = ask.ask("What did Ana say?", str(tmp_path), _client("She listed topics [2][5].", calls), "m", recording="call")
    assert result["whole"] and len(calls) == 1  # no keyword expansion: everything is sent
    assert result["sources"] == ask.passages(ask.find_recordings(str(tmp_path))[:1], ask.WHOLE_PASSAGE_CHARS, overlap=False)
    assert len(result["sources"]) == 6  # one long line each: no overlap, nothing sent twice
    prompt = calls[0][1]["content"]
    assert all(f"line number {i}" in prompt for i in range(6)) and "unrelated" not in prompt
    assert ask.cited_numbers(result["answer"]) == {2, 5}

    monkeypatch.setattr(ask, "WHOLE_CHARS", 100)  # too long: back to searching
    calls.clear()
    result = ask.ask("topic 3", str(tmp_path), _client('{"keywords": []}', calls), "m", recording="call")
    assert not result["whole"] and len(calls) == 2
