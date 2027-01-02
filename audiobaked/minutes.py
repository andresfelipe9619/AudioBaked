"""Meeting minutes as a Word document (.docx), from what a run already made.

    <name>_minutes.docx  =  title, date, length, attendees
                          + <name>_analysis.md (summary, decisions...)
                          + <name>_actions.json as a table
                          + talk time per speaker (from _segments.json)

No extra dependency: a .docx is a zip of XML files, written here directly.
It opens in Word, Google Docs, LibreOffice and Pages.
"""
import datetime
import json
import os
import re
import zipfile
from xml.sax.saxutils import escape

from audiobaked import speaker_stats as stats_lib

ACTION_KEYS = ["task", "owner", "due", "priority", "notes"]
# Sections of the analysis that the minutes show better from data.
ACTION_HEADINGS = {"action items", "action item", "acciones", "tareas", "próximos pasos", "action items and owners"}
LABELS = {
    "en": {"action_items": "Action items", "talk_time": "Talk time", "attendees": "Attendees",
           "columns": ["Task", "Owner", "Due", "Priority", "Notes"],
           "stats": ["Speaker", "Share", "Time", "Turns", "Longest turn"], "at": "at",
           "no_analysis": "No analysis yet: run with --analyze for the summary and decisions.",
           "no_actions": "No action items were found.", "made": "Made with AudioBaked", "from": "from",
           "months": ["January", "February", "March", "April", "May", "June", "July", "August", "September",
                      "October", "November", "December"]},
    "es": {"action_items": "Tareas", "talk_time": "Tiempo de palabra", "attendees": "Asistentes",
           "columns": ["Tarea", "Responsable", "Fecha", "Prioridad", "Notas"],
           "stats": ["Persona", "Parte", "Tiempo", "Turnos", "Turno más largo"], "at": "en",
           "no_analysis": "Sin análisis todavía: ejecuta con --analyze para el resumen y las decisiones.",
           "no_actions": "No se encontraron tareas.", "made": "Hecho con AudioBaked", "from": "a partir de",
           "months": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
                      "octubre", "noviembre", "diciembre"]},
}
_BAD_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except OSError:
        return None


# ---------------------------------------------------------------- inputs

def pick_language(language, analysis):
    """'es' for Spanish (asked for, or the analysis has Spanish headings), else 'en'."""
    if language:
        return "es" if str(language).lower().split("-")[0] == "es" else "en"
    return "es" if re.search(r"^#+\s*(resumen|decisiones|tareas|asistentes)\b", analysis or "", re.I | re.M) else "en"


def gather(execution_dir, name, language=None):
    """Everything the minutes need, from the files in execution_dir."""
    source = _load_json(os.path.join(execution_dir, "source.json"))
    source = source if isinstance(source, dict) else {}
    segments = _load_json(os.path.join(execution_dir, f"{name}_segments.json"))
    segments = segments if isinstance(segments, list) else []
    names = _load_json(os.path.join(execution_dir, "speakers.json"))
    names = names if isinstance(names, dict) else {}
    actions = _load_json(os.path.join(execution_dir, f"{name}_actions.json"))
    actions = actions.get("action_items") if isinstance(actions, dict) else None
    ends = [float(s.get("end") or 0) for s in segments if isinstance(s, dict)]

    date = None
    upload = str(source.get("upload_date") or "")
    if re.fullmatch(r"\d{8}", upload):
        date = datetime.date(int(upload[:4]), int(upload[4:6]), int(upload[6:]))
    else:
        for candidate in (f"{name}_segments.json", f"{name}.txt"):
            path = os.path.join(execution_dir, candidate)
            if os.path.isfile(path):
                date = datetime.date.fromtimestamp(os.path.getmtime(path))
                break
    analysis = _read(os.path.join(execution_dir, f"{name}_analysis.md"))
    return {
        "lang": pick_language(language, analysis),
        "name": name,
        "title": str(source.get("title") or name),
        "source": source.get("webpage_url") or source.get("url"),
        "date": date,
        "seconds": max(ends) if ends else None,
        "analysis": analysis,
        "actions": [a for a in actions if isinstance(a, dict)] if isinstance(actions, list) else None,
        "stats": stats_lib.compute(segments, names) if segments else [],
    }


# ---------------------------------------------------------------- XML pieces

def _text(value):
    return escape(_BAD_XML.sub("", str(value)))


def _run(text, bold=False, italic=False, code=False, color=None, size=None):
    props = "".join([
        "<w:b/>" if bold else "", "<w:i/>" if italic else "",
        '<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>' if code else "",
        f'<w:color w:val="{color}"/>' if color else "", f'<w:sz w:val="{size}"/>' if size else ""])
    parts = str(text).split("\n")
    body = "<w:br/>".join(f'<w:t xml:space="preserve">{_text(p)}</w:t>' for p in parts)
    return f"<w:r>{f'<w:rPr>{props}</w:rPr>' if props else ''}{body}</w:r>"


INLINE = re.compile(r"(\*\*[^*]+\*\*|__[^_]+__|`[^`]+`|\[[^\]]+\]\([^)]+\)|(?<![\w*])\*[^*\s][^*]*\*(?!\w)|(?<!\w)_[^_\s][^_]*_(?!\w))")


def _inline(text, **base):
    """Markdown bold, italic, `code` and [links](url) to runs."""
    out = []
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece[:2] in ("**", "__") and piece[-2:] == piece[:2] and len(piece) > 4:
            out.append(_run(piece[2:-2], bold=True, **base))
        elif piece[0] == "`" and piece[-1] == "`" and len(piece) > 2:
            out.append(_run(piece[1:-1], code=True, **base))
        elif piece[0] == "[" and "](" in piece:
            out.append(_run(piece[1:piece.index("](")], **base))
        elif piece[0] in "*_" and piece[-1] == piece[0] and len(piece) > 2:
            out.append(_run(piece[1:-1], italic=True, **base))
        else:
            out.append(_run(piece, **base))
    return "".join(out)


def _para(runs, style=None, num=None, level=0, keep_next=False):
    props = "".join([
        f'<w:pStyle w:val="{style}"/>' if style else "",
        "<w:keepNext/>" if keep_next else "",
        f'<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{num}"/></w:numPr>' if num else ""])
    return f"<w:p>{f'<w:pPr>{props}</w:pPr>' if props else ''}{runs}</w:p>"


def _table(header, rows, widths=None):
    """A table with a shaded header row. widths: twentieths of a point, one per column."""
    widths = widths or [9000 // len(header)] * len(header)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

    def cell(text, width, head=False):
        shade = '<w:shd w:val="clear" w:color="auto" w:fill="EDEAE4"/>' if head else ""
        runs = _run(text, bold=True) if head else _inline(str(text))
        return (f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                f'{_para(runs, "TableText")}</w:tc>')

    head = "<w:tr><w:trPr><w:tblHeader/></w:trPr>" + "".join(cell(h, w, True) for h, w in zip(header, widths)) + "</w:tr>"
    body = "".join("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cell(v, w) for v, w in zip(row, widths)) + "</w:tr>"
                   for row in rows)
    return (f'<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/>'
            f'<w:tblLook w:firstRow="1" w:noVBand="1"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{head}{body}</w:tbl>'
            + _para(""))  # Word needs a paragraph after a table


# ---------------------------------------------------------------- Markdown

TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


def _cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def markdown(text, replace=None, lists=None):
    """The analysis's Markdown as document XML: headings, paragraphs, bullet and numbered lists, tables.
    replace: {lower-case heading: xml}; such a section (## or #) is replaced by that xml, once.
    lists: a list that gets one entry per numbered list, so each starts again at 1 (see numbering_xml).
    Returns (xml, set of the replace keys used)."""
    replace = replace or {}
    lists = [] if lists is None else lists
    in_numbered = False
    out, para, skipping, used = [], [], False, set()
    lines = text.replace("\r\n", "\n").split("\n")

    def flush():
        if para:
            out.append(_para(_inline(" ".join(para))))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        stripped = line.strip()
        heading = re.match(r"^(#{1,6})\s+(.*?)\s*#*$", stripped)
        if heading:
            flush()
            in_numbered = False
            title = heading.group(2).strip()
            level = len(heading.group(1))
            if level <= 2:
                key = re.sub(r"[*_`:]", "", title).strip().lower()
                skipping = key in replace
                if skipping and key not in used:
                    used.add(key)
                    out.append(replace[key])
            if not skipping:
                out.append(_para(_inline(title), "Heading1" if level <= 2 else "Heading2", keep_next=True))
            i += 1
            continue
        if skipping:
            i += 1
            continue
        if stripped.startswith("|") and i + 1 < len(lines) and TABLE_RULE.match(lines[i + 1]):
            flush()
            in_numbered = False
            header = _cells(stripped)
            rows, i = [], i + 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = _cells(lines[i])
                rows.append((cells + [""] * len(header))[:len(header)])
                i += 1
            out.append(_table(header, rows))
            continue
        bullet = re.match(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$", line)
        if bullet:
            flush()
            level = min(len(bullet.group(1).replace("\t", "  ")) // 2, 2)
            task = re.match(r"^\[( |x|X)\]\s+(.*)$", bullet.group(3))
            content = ("☑ " if task.group(1).strip() else "☐ ") + task.group(2) if task else bullet.group(3)
            numbered = bullet.group(2)[0].isdigit()
            if numbered and not (in_numbered and lists):
                lists.append(FIRST_LIST_ID + len(lists))
            in_numbered = numbered or (in_numbered and level > 0)
            out.append(_para(_inline(content), "ListParagraph", num=lists[-1] if numbered else 1, level=level))
            i += 1
            continue
        elif not stripped:
            flush()
            i += 1
            continue  # a blank line inside a list keeps its numbering
        elif re.fullmatch(r"[-*_]{3,}", stripped):
            flush()
        elif stripped.startswith(">"):
            flush()
            out.append(_para(_inline(stripped.lstrip("> ")), "Quote"))
        else:
            para.append(stripped)
        in_numbered = False
        i += 1
    flush()
    return "".join(out), used


def split_title(text):
    """(title, rest) when the analysis opens with one '# Title' line, else (None, text)."""
    match = re.match(r"\s*#\s+(.+?)\s*#*\s*(?:\n|$)", text or "")
    if not match or re.search(r"^#\s+", text[match.end():], re.M):
        return None, text
    return re.sub(r"[*_`]", "", match.group(1)).strip(), text[match.end():]


def _heading_present(text, words):
    return any(re.sub(r"[*_`:]", "", h).strip().lower() in words
               for h in re.findall(r"^#{1,2}\s+(.*?)\s*#*$", text or "", re.M))


# ---------------------------------------------------------------- document

def _date(day, lang):
    month = LABELS[lang]["months"][day.month - 1]
    return f"{day.day} de {month} de {day.year}" if lang == "es" else f"{month} {day.day}, {day.year}"


def doc_title(info):
    """The download's title, else the analysis's '# Title', else the recording's name."""
    heading = split_title(info["analysis"] or "")[0]
    return info["title"] if info["title"] != info["name"] or not heading else heading


def body_xml(info, lists=None):
    t = LABELS[info.get("lang") or "en"]
    heading, analysis = split_title(info["analysis"] or "")
    parts = [_para(_run(doc_title(info)), "Title")]
    meta = []
    if info["date"]:
        meta.append(_date(info["date"], info.get("lang") or "en"))
    if info["seconds"]:
        meta.append(stats_lib.fmt_duration(info["seconds"]))
    attendees = [s["speaker"] for s in info["stats"]]
    if attendees and not _heading_present(analysis, {"attendees", "asistentes", "participants", "participantes"}):
        meta.append(f"{t['attendees']}: " + ", ".join(attendees))
    if meta:
        parts.append(_para(_run(" · ".join(meta), color="6B665E"), "Subtitle"))

    actions, action_xml = info["actions"], ""
    if actions is not None:
        action_xml = _para(_run(t["action_items"]), "Heading1", keep_next=True)
        if actions:
            rows = [[a.get(key) or "—" for key in ACTION_KEYS] for a in actions]
            action_xml += _table(t["columns"], rows, [3400, 1500, 1300, 1000, 2400])
        else:
            action_xml += _para(_run(t["no_actions"], italic=True))
    used = set()
    if analysis.strip():
        # The action-item table goes where the analysis had its own action items.
        xml, used = markdown(analysis, {h: action_xml for h in ACTION_HEADINGS} if action_xml else None, lists)
        parts.append(xml)
    else:
        parts.append(_para(_run(t["no_analysis"], italic=True, color="6B665E")))
    if action_xml and not used:
        parts.append(action_xml)

    if info["stats"]:
        parts.append(_para(_run(t["talk_time"]), "Heading1", keep_next=True))
        rows = [[s["speaker"], f"{s['share_percent']:g}%", stats_lib.fmt_duration(s["talk_seconds"]), s["turns"],
                 f"{stats_lib.fmt_duration(s['longest_turn_seconds'])} {t['at']} {stats_lib.fmt_duration(s['longest_turn_start'])}"]
                for s in info["stats"]]
        parts.append(_table(t["stats"], rows, [2800, 1200, 1400, 1000, 2600]))

    return "".join(parts)


def footer_xml(info):
    t = LABELS[info.get("lang") or "en"]
    text = t["made"] + (f" {t['from']} {info['source']}" if info["source"] else "") + "."
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:ftr {NS}>'
            f'{_para(_run(text, color="8A857C", size=16))}</w:ftr>')


NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')

STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles {NS}>
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="Calibri" w:cs="Calibri"/>
<w:sz w:val="22"/><w:szCs w:val="22"/><w:lang w:val="en-US"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="276" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="60"/></w:pPr><w:rPr><w:b/><w:color w:val="2B2A28"/><w:sz w:val="48"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Subtitle"><w:name w:val="Subtitle"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="240"/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:spacing w:before="320" w:after="100"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:color w:val="B4542A"/><w:sz w:val="30"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/><w:next w:val="Normal"/><w:qFormat/>
<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="60"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="ListParagraph"><w:name w:val="List Paragraph"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:spacing w:after="60"/><w:ind w:left="720"/><w:contextualSpacing/></w:pPr></w:style>
<w:style w:type="paragraph" w:styleId="Quote"><w:name w:val="Quote"/><w:basedOn w:val="Normal"/><w:qFormat/>
<w:pPr><w:ind w:left="567"/></w:pPr><w:rPr><w:i/><w:color w:val="6B665E"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="TableText"><w:name w:val="Table Text"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:before="40" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr><w:rPr><w:sz w:val="20"/></w:rPr></w:style>
<w:style w:type="table" w:styleId="Grid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>
<w:top w:val="single" w:sz="4" w:color="D6D1C8"/><w:left w:val="single" w:sz="4" w:color="D6D1C8"/>
<w:bottom w:val="single" w:sz="4" w:color="D6D1C8"/><w:right w:val="single" w:sz="4" w:color="D6D1C8"/>
<w:insideH w:val="single" w:sz="4" w:color="D6D1C8"/><w:insideV w:val="single" w:sz="4" w:color="D6D1C8"/>
</w:tblBorders><w:tblCellMar><w:left w:w="100" w:type="dxa"/><w:right w:w="100" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>"""


def _levels(fmt, texts):
    return "".join(
        f'<w:lvl w:ilvl="{i}"><w:start w:val="1"/><w:numFmt w:val="{fmt}"/><w:lvlText w:val="{t}"/>'
        f'<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="{360 * (i + 2)}" w:hanging="360"/></w:pPr></w:lvl>'
        for i, t in enumerate(texts))


FIRST_LIST_ID = 2  # numId 1 is bullets; each numbered list gets its own id from here, restarting at 1


def numbering_xml(lists):
    nums = "".join(f'<w:num w:numId="{n}"><w:abstractNumId w:val="2"/>'
                   f'<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>' for n in lists)
    return (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:numbering {NS}>'
            f'<w:abstractNum w:abstractNumId="1">{_levels("bullet", ["•", "◦", "▪"])}</w:abstractNum>'
            f'<w:abstractNum w:abstractNumId="2">{_levels("decimal", ["%1.", "%2.", "%3."])}</w:abstractNum>'
            f'<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num>{nums}</w:numbering>')

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
</Relationships>"""

APP = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>AudioBaked</Application></Properties>"""


def _core(title):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{_text(title)}</dc:title><dc:creator>AudioBaked</dc:creator>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>'
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified></cp:coreProperties>')


def write_docx(info, path):
    """Write the minutes to path (atomically). Returns path."""
    lists = []
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document {NS}><w:body>{body_xml(info, lists)}'
                '<w:sectPr><w:footerReference w:type="default" r:id="rId3"/><w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1300" w:right="1300" w:bottom="1300" w:left="1300" w:header="708" w:footer="708" w:gutter="0"/>'
                '</w:sectPr></w:body></w:document>')
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)  # must come first
        z.writestr("_rels/.rels", ROOT_RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/numbering.xml", numbering_xml(lists))
        z.writestr("word/footer1.xml", footer_xml(info))
        z.writestr("word/_rels/document.xml.rels", DOC_RELS)
        z.writestr("docProps/core.xml", _core(doc_title(info)))
        z.writestr("docProps/app.xml", APP)
    os.replace(tmp, path)
    return path


def build(execution_dir, name, path=None, language=None):
    """Gather and write <name>_minutes.docx. Returns (path, info)."""
    info = gather(execution_dir, name, language)
    path = path or os.path.join(execution_dir, f"{name}_minutes.docx")
    return write_docx(info, path), info
