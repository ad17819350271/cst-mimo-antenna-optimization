# -*- coding: utf-8 -*-
"""Convert the engineering-optimization assignment Markdown to a Word document."""
import re
from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC = r"E:\dsh-data\cst-opt\工程优化作业_双频MIMO天线.md"
DST = r"E:\dsh-data\cst-opt\工程优化作业_双频MIMO天线.docx"


def set_cn_font(run, name="宋体", size=None, bold=None, color=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size: run.font.size = Pt(size)
    if bold is not None: run.font.bold = bold
    if color: run.font.color.rgb = color


def add_runs_with_inline(p, text, base_size=10.5, base_font="宋体"):
    """Handle **bold** and `code` inline markers."""
    parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2]); set_cn_font(r, base_font, base_size, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            r = p.add_run(part[1:-1]); set_cn_font(r, "Consolas", base_size - 0.5, color=RGBColor(0xC0,0x39,0x2B))
        else:
            r = p.add_run(part); set_cn_font(r, base_font, base_size)


def shade_cell(cell, fill="E8EEF7"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def main():
    doc = Document()
    # page margins
    for s in doc.sections:
        s.top_margin = Cm(2.5); s.bottom_margin = Cm(2.5)
        s.left_margin = Cm(2.6); s.right_margin = Cm(2.6)

    lines = open(SRC, encoding="utf-8").read().split("\n")
    i = 0
    in_code = False
    code_buf = []
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("```"):
            if in_code:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.6)
                p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(6)
                r = p.add_run("\n".join(code_buf))
                set_cn_font(r, "Consolas", 9, color=RGBColor(0x2C,0x3E,0x50))
                code_buf = []; in_code = False
            else:
                in_code = True
            i += 1; continue
        if in_code:
            code_buf.append(line); i += 1; continue

        if not line.strip():
            i += 1; continue

        # headings
        m = re.match(r"^(#{1,4})\s+(.+)$", line)
        if m:
            lvl = len(m.group(1)); txt = m.group(2).strip()
            if lvl == 1:
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(txt); set_cn_font(r, "黑体", 18, bold=True)
                p.paragraph_format.space_after = Pt(10)
            else:
                p = doc.add_heading(level=lvl-1)
                r = p.add_run(txt); set_cn_font(r, "黑体", 15 if lvl==2 else (12.5 if lvl==3 else 11), bold=True)
            i += 1; continue

        # horizontal rule
        if re.match(r"^---+$", line.strip()):
            p = doc.add_paragraph()
            pPr = p._p.get_or_add_pPr(); pbdr = OxmlElement("w:pBdr")
            b = OxmlElement("w:bottom"); b.set(qn("w:val"),"single"); b.set(qn("w:sz"),"6")
            b.set(qn("w:space"),"1"); b.set(qn("w:color"),"AAAAAA")
            pbdr.append(b); pPr.append(pbdr)
            i += 1; continue

        # table: header row + separator + data rows
        if line.strip().startswith("|") and i+1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i+1]):
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            t = doc.add_table(rows=1, cols=len(header))
            t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j,h in enumerate(header):
                cell = t.rows[0].cells[j]; cell.text = ""
                p = cell.paragraphs[0]; add_runs_with_inline(p, h, base_size=9.5, base_font="黑体")
                shade_cell(cell, "D6E4F0")
            for row in rows:
                cells = t.add_row().cells
                for j,val in enumerate(row[:len(header)]):
                    cells[j].text = ""
                    p = cells[j].paragraphs[0]; add_runs_with_inline(p, val, base_size=9.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        # blockquote
        if line.lstrip().startswith(">"):
            txt = line.lstrip()[1:].strip()
            p = doc.add_paragraph(); p.paragraph_format.left_indent = Cm(0.6)
            add_runs_with_inline(p, txt, base_size=10)
            for r in p.runs: r.font.color.rgb = RGBColor(0x55,0x55,0x55)
            i += 1; continue

        # bullet list
        m = re.match(r"^(\s*)[-*]\s+(.+)$", line)
        if m:
            indent = len(m.group(1))
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Cm(0.7 + 0.5*(indent//2))
            add_runs_with_inline(p, m.group(2))
            i += 1; continue

        # numbered list
        m = re.match(r"^(\s*)(\d+)\.\s+(.+)$", line)
        if m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.left_indent = Cm(0.7 + 0.5*(len(m.group(1))//2))
            add_runs_with_inline(p, m.group(3))
            i += 1; continue

        # normal paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.25
        add_runs_with_inline(p, line.strip())
        i += 1

    doc.save(DST)
    print("saved:", DST)
    print("paragraphs:", len(doc.paragraphs), "tables:", len(doc.tables))


if __name__ == "__main__":
    main()
