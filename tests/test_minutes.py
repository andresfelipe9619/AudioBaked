import json
import re
import zipfile
from types import SimpleNamespace
from xml.dom import minidom

from audiobaked import minutes

ANALYSIS = """# Planning call

## Summary
Revenue is **up 8%** & costs are <flat>.

## Decisions
1. Keep the budget.
2. Hire two people.

## Action items
| Task | Owner |
|---|---|
| from the analysis | x |

## Open questions
1. Who covers support?
- [x] done thing
"""


def make(tmp_path, analysis=ANALYSIS, actions=True, source=None):
    d = tmp_path / "call"
    d.mkdir()
    (d / "call_segments.json").write_text(json.dumps([
        {"start": 0, "end": 30, "text": "hola", "speaker": "SPEAKER_00"},
        {"start": 31, "end": 40, "text": "sí", "speaker": "SPEAKER_01"}]))
    (d / "speakers.json").write_text(json.dumps({"SPEAKER_00": "Ana"}))
    if analysis is not None:
        (d / "call_analysis.md").write_text(analysis, encoding="utf-8")
    if actions:
        (d / "call_actions.json").write_text(json.dumps({"action_items": [
            {"task": "Send the report", "owner": "Ana", "due": "Friday", "priority": "high", "notes": None}]}))
    if source:
        (d / "source.json").write_text(json.dumps(source))
    return d


def parts(path):
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        xml = {n: z.read(n).decode("utf-8") for n in names}
    for n, text in xml.items():
        if n.endswith((".xml", ".rels")):
            minidom.parseString(text.encode("utf-8"))  # every part is well-formed XML
    return names, xml


def texts(document):
    return re.findall(r"<w:t[^>]*>([^<]*)</w:t>", document)


def test_minutes_document(tmp_path):
    d = make(tmp_path)
    path, info = minutes.build(str(d), "call")
    names, xml = parts(path)
    assert names[0] == "[Content_Types].xml" and "word/footer1.xml" in names
    doc = xml["word/document.xml"]
    words = texts(doc)
    assert words[0] == "Planning call"  # the analysis's "# Title" becomes the document title
    assert "Attendees: Ana, SPEAKER_01" in words[1] and "0:40" in words[1]
    assert "up 8%" in words and "<w:b/>" in doc and "&amp; costs are &lt;flat&gt;." in doc
    assert "from the analysis" not in words  # replaced by the action-item table...
    assert words.index("Action items") < words.index("Send the report") < words.index("Open questions")  # ...in place
    assert "Talk time" in words and "Ana" in words and "☑ done thing" in words
    assert "Made with AudioBaked." in texts(xml["word/footer1.xml"])
    # Each numbered list starts again at 1.
    ids = re.findall(r'<w:numId w:val="(\d+)"/>', doc)
    assert ids[:2] == ["2", "2"] and ids[2] == "3"
    assert 'w:numId="3"' in xml["word/numbering.xml"] and "<dc:title>Planning call</dc:title>" in xml["docProps/core.xml"]


def test_minutes_without_analysis_in_spanish(tmp_path):
    d = make(tmp_path, analysis=None, actions=False,
             source={"title": "Reunión semanal", "upload_date": "20240502", "webpage_url": "https://youtu.be/x"})
    path, info = minutes.build(str(d), "call", language="es")
    words = texts(parts(path)[1]["word/document.xml"])
    assert words[0] == "Reunión semanal" and words[1].startswith("2 de mayo de 2024")
    assert "Tiempo de palabra" in words and "Tareas" not in words and words[2].startswith("Sin análisis")
    assert "https://youtu.be/x" in texts(parts(path)[1]["word/footer1.xml"])[0]
    assert minutes.pick_language(None, "## Resumen\nx") == "es" and minutes.pick_language("en", "## Resumen") == "en"


def test_markdown_tables_and_lists():
    lists = []
    xml, used = minutes.markdown("## A\n| a | b |\n|:-|-:|\n| 1 | 2 | 3 |\n\n- x\n  - y\n\n---\ntext `code` [link](http://x)", lists=lists)
    assert "<w:tbl>" in xml and texts(xml)[:5] == ["A", "a", "b", "1", "2"] and "3" not in texts(xml)
    assert '<w:ilvl w:val="1"/>' in xml and "link" in texts(xml) and "http://x" not in xml and lists == [] and used == set()
    assert minutes.split_title("# T\n## A") == ("T", "## A") and minutes.split_title("# T\n# U")[0] is None


def test_main_writes_minutes(tmp_path):
    from audiobaked import main
    d = make(tmp_path, analysis=None, actions=False)
    paths = main.output_paths(str(d), "call")
    assert main.write_minutes(paths, str(d), "call", SimpleNamespace(language=None)) == str(d / "call_minutes.docx")
    assert zipfile.is_zipfile(d / "call_minutes.docx") and not (d / "call_minutes.docx.tmp").exists()
