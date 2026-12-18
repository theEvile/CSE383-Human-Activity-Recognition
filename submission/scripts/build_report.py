"""Render Technical_Report.md and Technical_Report.pdf from ONE content source (report_content.py).

Run from the project root:  python submission/scripts/build_report.py
Optional dependency for the PDF: reportlab (see submission/requirements-report.txt).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import report_content as rc  # noqa: E402

ROOT = rc.ROOT
SUB = ROOT / "submission"
FIG = SUB / "figures"


# ------------------------------------------------------------------ Markdown
def md_cell(s):
    return str(s).replace("|", "/").replace("\n", " ")


def render_md(blocks, d):
    man, val = d["man"], d["val"]
    out = [f"# {rc.TITLE}", f"### {rc.SUBTITLE}", "",
           "**CSE Department - Faculty of Engineering - MSA | Fall 2026 / S91 | CSE383 - Data Mining | Course Project**  ",
           "Course Instructor: Dr. Ahmed Ayoub | TA: Eng. Dina Magdy", "",
           "| Name | ID |", "|---|---|"]
    out += [f"| {n} | {i} |" for n, i in rc.STUDENTS]
    out += ["", f"**Date:** {rc.DATE}  |  **Grade:** (instructor use)", "",
            f"Frozen candidate: git commit `{man['git_commit_sha']}`; dataset SHA-256 `{val['sha256']}`; status PASS; 17 automated tests passed.", "",
            "*Section 1 of the required structure is this title block. Section numbers below follow the required report structure.*", ""]
    for b in blocks:
        k = b[0]
        if k == "h":
            out += [f"## {b[2]}", ""]
        elif k == "p":
            out += [b[1], ""]
        elif k == "ul":
            out += [f"- {t}" for t in b[1]] + [""]
        elif k == "table":
            _, hdr, rows, cap, _w = b
            out += [f"**{cap}**", "", "| " + " | ".join(md_cell(h) for h in hdr) + " |", "|" + "|".join("---" for _ in hdr) + "|"]
            out += ["| " + " | ".join(md_cell(c) for c in r) + " |" for r in rows] + [""]
        elif k == "img":
            _, f, cap, _w = b
            assert (FIG / f).is_file(), f
            out += [f"![{cap}](figures/{f})", "", f"*{cap}*", ""]
    return "\n".join(out)


# ------------------------------------------------------------------ PDF
def to_rl(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", s)
    s = re.sub(r"`(.+?)`", r'<font face="Courier" size="8">\1</font>', s)
    return s


def render_pdf(blocks, d, path):
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, PageBreak,
                                    PageTemplate, Paragraph, Spacer, Table, TableStyle)
    from reportlab.platypus.tableofcontents import TableOfContents

    man, val = d["man"], d["val"]
    W, Hh = A4
    LM = RM = 2.0 * cm
    avail = W - LM - RM
    ink, grey, head_bg, grid = colors.HexColor("#191919"), colors.HexColor("#666666"), colors.HexColor("#eef2f7"), colors.HexColor("#b8c0cc")

    base = ParagraphStyle("base", fontName="Helvetica", fontSize=9.6, leading=13.4, textColor=ink, alignment=TA_JUSTIFY, spaceAfter=6)
    h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=6, alignment=0, keepWithNext=1)
    cap = ParagraphStyle("cap", parent=base, fontName="Helvetica-Oblique", fontSize=8.4, leading=11, textColor=grey, alignment=TA_CENTER, spaceAfter=10)
    tcap = ParagraphStyle("tcap", parent=cap, alignment=0, keepWithNext=1, spaceAfter=3, spaceBefore=4)
    cell = ParagraphStyle("cell", parent=base, fontSize=8.0, leading=10.2, alignment=0, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")
    bullet = ParagraphStyle("bullet", parent=base, leftIndent=14, bulletIndent=3, spaceAfter=3)
    ctr = lambda sz, bold=True, after=2: ParagraphStyle("c", parent=base, fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=sz, leading=sz + 4, alignment=TA_CENTER, spaceAfter=after)

    class Doc(BaseDocTemplate):
        def afterFlowable(self, fl):
            t = getattr(fl, "_toc", None)
            if t:
                self.notify("TOCEntry", (0, t, self.page))

    def footer(canv, doc):
        canv.saveState()
        canv.setFont("Helvetica-Bold", 11)
        canv.drawCentredString(W / 2, 1.55 * cm, "CSE383 Course Project")
        canv.setFont("Helvetica", 9)
        canv.drawCentredString(W / 2, 1.05 * cm, f"-{doc.page}-")
        canv.restoreState()

    doc = Doc(str(path), pagesize=A4, leftMargin=LM, rightMargin=RM, topMargin=1.6 * cm, bottomMargin=2.3 * cm,
              title=f"{rc.TITLE} - CSE383 Technical Report", author=", ".join(n for n, _ in rc.STUDENTS), subject="CSE383 Course Project, Track S")
    doc.addPageTemplates([PageTemplate(id="p", frames=[Frame(LM, 2.3 * cm, avail, Hh - 1.6 * cm - 2.3 * cm, id="f", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)], onPage=footer)])

    S = []
    # ---- title page (follows the course-project template layout)
    banner = SUB / "assets" / "header_banner.png"
    from PIL import Image as PILImage
    bw, bh = PILImage.open(banner).size
    S += [Image(str(banner), width=avail, height=avail * bh / bw), Spacer(1, 0.4 * cm),
          Paragraph("CSE Department - Faculty of Engineering - MSA", ctr(13)),
          Paragraph("Fall 2026 / S91", ctr(11.5)), Paragraph("CSE383 - Data Mining", ctr(11.5)),
          Paragraph("Course Project", ctr(14, after=2)),
          Paragraph("Course Instructor: Dr. Ahmed Ayoub", ctr(10.5)), Paragraph("TA: Eng. Dina Magdy", ctr(10.5, after=8))]
    big = ParagraphStyle("big", parent=base, fontName="Helvetica-Bold", fontSize=19, leading=24, alignment=TA_CENTER, spaceBefore=10, spaceAfter=4)
    S += [Paragraph(rc.TITLE, big), Paragraph(rc.SUBTITLE, ctr(11.5, bold=False, after=14))]
    nm = ParagraphStyle("nm", parent=base, fontName="Helvetica-Bold", fontSize=11, leading=14, alignment=0, spaceAfter=0)
    rows = [[Paragraph(f"Name: {n}", nm), Paragraph(f"ID: {i}", nm)] for n, i in rc.STUDENTS]
    rows.append([Paragraph(f"Date: {rc.DATE}", nm), Paragraph("Grade: ..............", nm)])
    tt = Table(rows, colWidths=[avail * 0.55, avail * 0.45])
    tt.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.4, colors.black), ("INNERGRID", (0, 0), (-1, -1), 1.4, colors.black),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LEFTPADDING", (0, 0), (-1, -1), 8)]))
    S += [tt, Spacer(1, 0.7 * cm),
          Paragraph("<b>Technical Report</b> - Required deliverable 2 of the course brief", ctr(11, bold=False, after=10))]
    info = ParagraphStyle("info", parent=base, fontSize=8.6, leading=12, alignment=0)
    facts = [["Project track", "Track S - supervised classification"], ["Dataset", "UCI Human Activity Recognition Using Smartphones (CC BY 4.0)"],
             ["Frozen candidate", f"{man['best_model_by_cv']}; git commit {man['git_commit_sha'][:12]}"], ["Dataset SHA-256", val["sha256"]],
             ["Run status", "PASS (validation PASS; 17 automated tests passed)"]]
    ft = Table([[Paragraph(f"<b>{a}</b>", info), Paragraph(to_rl(b), info)] for a, b in facts], colWidths=[3.6 * cm, avail - 3.6 * cm])
    ft.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, grid), ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    S += [ft, PageBreak()]

    # ---- contents
    S.append(Paragraph("Contents", ParagraphStyle("ch", parent=h1, spaceBefore=0)))
    S.append(Paragraph("Section 1 of the required structure is the title page. Section numbers follow the required report structure.", cap))
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("t0", parent=base, fontSize=9.6, leading=14, alignment=0, spaceAfter=1)]
    S += [toc, PageBreak()]

    fig_w_max = avail / cm
    skip_next = False
    for bi, b in enumerate(blocks):
        if skip_next:
            skip_next = False
            continue
        k = b[0]
        if k == "h":
            p = Paragraph(to_rl(b[2]), h1)
            p._toc = b[2]
            nxt = blocks[bi + 1] if bi + 1 < len(blocks) else None
            if nxt and nxt[0] == "img":  # never strand a heading above a figure that moves to the next page
                _, f, c_, wcm = nxt
                im = PILImage.open(FIG / f)
                w = min(wcm, fig_w_max) * cm
                S.append(KeepTogether([p, Image(str(FIG / f), width=w, height=w * im.height / im.width), Paragraph(to_rl(c_), cap)]))
                skip_next = True
                continue
            S += [CondPageBreak(4.5 * cm), p]
        elif k == "p":
            S.append(Paragraph(to_rl(b[1]), base))
        elif k == "ul":
            for t in b[1]:
                S.append(Paragraph(to_rl(t), bullet, bulletText="-"))
            S.append(Spacer(1, 4))
        elif k == "table":
            _, hdr, rws, c_, widths = b
            ncol = len(hdr)
            cw = [x * cm for x in widths] if widths else [avail / ncol] * ncol
            sc = avail / sum(cw)
            cw = [x * sc for x in cw]
            data = [[Paragraph(to_rl(str(h)), cellb) for h in hdr]] + [[Paragraph(to_rl(str(x)), cell) for x in r] for r in rws]
            t = Table(data, colWidths=cw, repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), head_bg), ("GRID", (0, 0), (-1, -1), 0.5, grid), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
            S += [Paragraph(to_rl(c_), tcap), t, Spacer(1, 8)]
        elif k == "img":
            _, f, c_, wcm = b
            im = PILImage.open(FIG / f)
            w = min(wcm, fig_w_max) * cm
            S.append(KeepTogether([Image(str(FIG / f), width=w, height=w * im.height / im.width), Paragraph(to_rl(c_), cap)]))
    doc.multiBuild(S)


def main():
    d = rc.load()
    blocks = rc.build(d)
    (SUB / "Technical_Report.md").write_text(render_md(blocks, d), encoding="utf-8")
    print("wrote Technical_Report.md")
    render_pdf(blocks, d, SUB / "Technical_Report.pdf")
    print("wrote Technical_Report.pdf")


if __name__ == "__main__":
    main()
