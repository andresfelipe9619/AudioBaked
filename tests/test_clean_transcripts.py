"""clean_transcripts.py: entity fixes and paragraph reflow."""
import json

from audiobaked import clean_transcripts as ct
def test_load_fixes(tmp_path):
    f = tmp_path / "fixes.json"
    f.write_text(json.dumps([{"pattern": r"\bsuper base\b", "replacement": "Supabase", "why": "tool"}]))
    assert ct.load_fixes(str(f)) == [(r"\bsuper base\b", "Supabase")]
    assert ct.load_fixes(str(tmp_path / "missing.json")) == []
    assert ct.load_fixes(None) == []


def test_clean_is_case_insensitive():
    assert ct.clean("Usamos Super Base y super base.", [(r"\bsuper base\b", "Supabase")]) == "Usamos Supabase y Supabase."


def test_reflow_joins_lines_into_paragraphs_of_four_sentences():
    text = "\n".join(["Uno.", "Dos?", "Tres!", "Cuatro.", "Cinco…", "seis"])
    out = ct.reflow(text)
    assert out == "Uno. Dos? Tres! Cuatro.\n\nCinco… seis\n"


def test_cli_writes_clean_copy(tmp_path, monkeypatch, capsys):
    src = tmp_path / "call.txt"
    src.write_text("hola\nsuper base.\n", encoding="utf-8")
    fixes = tmp_path / "fixes.json"
    fixes.write_text(json.dumps([{"pattern": "super base", "replacement": "Supabase"}]))
    monkeypatch.setattr("sys.argv", ["clean_transcripts.py", str(src), "--fixes", str(fixes)])
    ct.main()
    assert (tmp_path / "call.clean.txt").read_text(encoding="utf-8") == "hola Supabase.\n"
    assert src.read_text(encoding="utf-8") == "hola\nsuper base.\n"  # original untouched
    assert "1 substitution site" in capsys.readouterr().out
