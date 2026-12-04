"""Turn REPORT.md into REPORT.pdf with the result figures placed in the text.

Usage:
  python src/make_report_pdf.py --name "Your Name" --roll "Roll No" [--course "..."]
Without --name/--roll, blank lines are left to fill in by hand.
Fonts: uses macOS Arial Unicode / Arial / Menlo (they contain σ ⊖ ⊕ ‖ etc.);
falls back to Helvetica/Courier elsewhere (some symbols may then be missing).
"""
import argparse
import datetime
import os
import re

import cv2
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUP = "/System/Library/Fonts/Supplemental/"


def register_fonts():
    try:
        pdfmetrics.registerFont(TTFont("Body", SUP + "Arial Unicode.ttf"))
        pdfmetrics.registerFont(TTFont("Body-Bold", SUP + "Arial Bold.ttf"))
        pdfmetrics.registerFont(TTFont("Body-Italic", SUP + "Arial Italic.ttf"))
        pdfmetrics.registerFont(TTFont("Body-BoldItalic", SUP + "Arial Bold Italic.ttf"))
        pdfmetrics.registerFont(TTFont("Mono", "/System/Library/Fonts/Menlo.ttc", subfontIndex=0))
        pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold",
                                      italic="Body-Italic", boldItalic="Body-BoldItalic")
        return "Body", "Mono"
    except Exception:
        return "Helvetica", "Courier"


BODY, MONO = register_fonts()
ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", fontName=BODY, fontSize=18, leading=22, alignment=TA_CENTER, spaceAfter=4),
    "sub": ParagraphStyle("s", fontName=BODY, fontSize=11, leading=14, alignment=TA_CENTER, textColor=colors.HexColor("#444444")),
    "h2": ParagraphStyle("h2", fontName=BODY, fontSize=13.5, leading=17, spaceBefore=12, spaceAfter=5, textColor=colors.HexColor("#1a3d6d"), keepWithNext=1),
    "h3": ParagraphStyle("h3", fontName=BODY, fontSize=11, leading=14, spaceBefore=8, spaceAfter=3, textColor=colors.HexColor("#1a3d6d"), keepWithNext=1),
    "p": ParagraphStyle("p", fontName=BODY, fontSize=9.4, leading=12.6, spaceAfter=5),
    "quote": ParagraphStyle("q", fontName=BODY, fontSize=8.8, leading=11.5, textColor=colors.HexColor("#555555"), leftIndent=8, spaceAfter=6),
    "cell": ParagraphStyle("c", fontName=BODY, fontSize=7.9, leading=9.6),
    "cellh": ParagraphStyle("ch", fontName=BODY, fontSize=7.9, leading=9.6, textColor=colors.white),
    "code": ParagraphStyle("code", fontName=MONO, fontSize=7.6, leading=9.6, backColor=colors.HexColor("#f3f3f3"),
                           borderPadding=5, leftIndent=4, spaceBefore=3, spaceAfter=8),
    "cap": ParagraphStyle("cap", fontName=BODY, fontSize=8.3, leading=10.5, textColor=colors.HexColor("#444444"), spaceAfter=10),
}

# figures inserted at the END of the section whose heading starts with the key
FIGURES = {
    "### 5.1": [("outputs/vtest/task1/stages_frame00230.png",
                 "Task 1 stages on the real video (frame 230): (a) input, (b) raw MOG2 mask, grey = shadow, "
                 "(c) shadows removed, (d) opening, (e) closing, (f) final detections after the area filter.")],
    "### 5.2": [("outputs/synthetic/task1/stages_frame00217.png",
                 "The same stages on the synthetic video (frame 217), whose exact masks give the pixel scores in the table.")],
    "### 5.3": [("outputs/vtest/task2/counting_frame00500.png",
                 "Task 2 output (frame 500): yellow counting line, tracked boxes with IDs and trails, running counts. "
                 "Track #32 is a pair walking together, counted as one blob (failure case 2)."),
                ("outputs/vtest/eval/cumulative_counts.png",
                 "Cumulative crossings over time, program (dashed) vs hand annotation (solid), per direction.")],
    "### 5.4": [("outputs/vtest/task1/mog2_vs_own_gaussian_frame00230.png",
                 "MOG2 vs the own single-Gaussian model on the same frame: the fluttering barrier tape is detected as motion "
                 "by the own single Gaussian (e, f: thin line through the middle) but absorbed by MOG2's mixture (b, c); (d) shows the tape."),
                ("outputs/vtest/sweep/sweep_f1.png",
                 "Counting F1 on the held-out test part for each one-change variant.")],
}


def inline(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    code = []                      # protect `code` (may contain * or _) from bold/italic rules

    def keep(m):
        code.append(m.group(1))
        return f"\x00{len(code) - 1}\x00"
    text = re.sub(r"`([^`]+)`", keep, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\*\w])\*(?!\s)([^*]+?)\*(?![\*\w])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: f'<font name="{MONO}">{code[int(m.group(1))]}</font>', text)


def make_table(rows, width):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(set(c) <= set("-: ") for c in r)]
    ncol = max(len(r) for r in cells)
    cells = [r + [""] * (ncol - len(r)) for r in cells]
    plain = [[re.sub(r"[*`]", "", c) for c in r] for r in cells]
    lens = [max(min(len(r[i]), 60) for r in plain) + 4 for i in range(ncol)]
    longest_word = [max(len(w) for r in plain for w in (r[i].split() or [""])) for i in range(ncol)]
    widths = [width * l / sum(lens) for l in lens]
    need = [5.2 * (lw + 2) for lw in longest_word]          # ~5.2 pt per character at 7.9 pt
    for _ in range(3):                                         # widen narrow columns, shrink wide ones
        short = sum(max(0, n - w) for n, w in zip(need, widths))
        if short <= 0:
            break
        spare = [max(0, w - n) for n, w in zip(need, widths)]
        widths = [max(w, n) if n > w else w - short * sp / (sum(spare) or 1) for n, w, sp in zip(need, widths, spare)]
    data = [[Paragraph(inline(c), S["cellh"] if i == 0 else S["cell"]) for c in r] for i, r in enumerate(cells)]
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3d6d")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f5f9")]),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b8c2cc")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]))
    return t


class FigureCounter:
    n = 0


def figure(path, caption, width):
    full = os.path.join(ROOT, path)
    if not os.path.exists(full):
        return []
    h, w = cv2.imread(full).shape[:2]
    iw = min(width, w * 0.75, 7.4 * cm * w / h)           # at most 7.4 cm tall
    FigureCounter.n += 1
    return [KeepTogether([Spacer(1, 4), Image(full, width=iw, height=iw * h / w),
                          Paragraph(f"<b>Figure {FigureCounter.n}.</b> {inline(caption)}", S["cap"])])]


def build(md, out, name, roll, course):
    lines = open(md, encoding="utf-8").read().splitlines()
    width = A4[0] - 4 * cm
    story, pending, i = [], [], 0
    para, bullets, numbered = [], [], []

    def flush_text():
        nonlocal para, bullets, numbered
        if para:
            story.append(Paragraph(inline(" ".join(para)), S["p"])); para = []
        for items, kind in [(bullets, "bullet"), (numbered, "1")]:
            if items:
                story.append(ListFlowable([ListItem(Paragraph(inline(x), S["p"]), leftIndent=12) for x in items],
                                          bulletType=kind, start="1" if kind == "1" else "•",
                                          bulletFontName=BODY, bulletFontSize=8.5, leftIndent=12))
        bullets, numbered = [], []

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("# "):
            flush_text()
            title, _, sub = ln[2:].partition(" — ")
            story.append(Paragraph(inline(title), S["title"]))
            if sub:
                story.append(Paragraph(inline(sub), S["sub"]))
        elif ln.startswith("**Project") and len(story) <= 2:
            story.append(Paragraph(inline(ln.strip("*").replace("Digital Image and Video Processing", course)), S["sub"]))
            info = (f"Name: <b>{name}</b> &nbsp;&nbsp;&nbsp; Roll No: <b>{roll}</b>" if name or roll
                    else "Name: ______________________ &nbsp;&nbsp;&nbsp; Roll No: ______________")
            story += [Spacer(1, 6), Paragraph(info, S["sub"]),
                      Paragraph(f"{datetime.date.today():%d %B %Y}", S["sub"]), Spacer(1, 10)]
        elif ln.startswith("## ") or ln.startswith("### "):
            flush_text()
            for p, c in pending:
                story += figure(p, c, width)
            pending = []
            key = next((k for k in FIGURES if ln.startswith(k)), None)
            if key:
                pending = FIGURES[key]
            story.append(Paragraph(inline(ln.lstrip("# ")), S["h2"] if ln.startswith("## ") else S["h3"]))
        elif ln.startswith("```"):
            flush_text()
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            story.append(Preformatted("\n".join(lines[i + 1:j]), S["code"]))
            i = j
        elif ln.startswith("|"):
            flush_text()
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            story += [make_table(lines[i:j], width), Spacer(1, 7)]
            i = j - 1
        elif ln.startswith(">"):
            flush_text()
            q = []
            while i < len(lines) and lines[i].startswith(">"):
                q.append(lines[i].lstrip("> ")); i += 1
            story.append(Paragraph(inline(" ".join(q)), S["quote"]))
            continue
        elif re.match(r"^\s*- ", ln):
            if para:
                flush_text()
            bullets.append(re.sub(r"^\s*- ", "", ln))
        elif re.match(r"^\d+\. ", ln):
            if para:
                flush_text()
            numbered.append(re.sub(r"^\d+\. ", "", ln))
        elif ln.strip() == "":
            flush_text()
        else:
            if bullets or numbered:      # continuation line of a list item
                (bullets or numbered)[-1] += " " + ln.strip()
            else:
                para.append(ln.strip())
        i += 1
    flush_text()
    for p, c in pending:
        story += figure(p, c, width)

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont(BODY, 7.5)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1.2 * cm, "People Counting in Fixed-Camera Video — Project 41")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    doc = SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.9 * cm, title="People Counting in Fixed-Camera Video",
                            author=name or "", subject="Digital Image and Video Processing — Project 41")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def save_counting_frame(frame_no=500):
    """Grab one frame of the counting video as a figure (if not there yet)."""
    out = os.path.join(ROOT, f"outputs/vtest/task2/counting_frame{frame_no:05d}.png")
    vid = os.path.join(ROOT, "outputs/vtest/task2/task2_counting.mp4")
    if not os.path.exists(out) and os.path.exists(vid):
        cap = cv2.VideoCapture(vid)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)
        ok, f = cap.read()
        if ok:
            cv2.imwrite(out, f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="")
    ap.add_argument("--roll", default="")
    ap.add_argument("--course", default="Digital Image and Video Processing")
    ap.add_argument("--md", default=os.path.join(ROOT, "REPORT.md"))
    ap.add_argument("--out", default=os.path.join(ROOT, "REPORT.pdf"))
    a = ap.parse_args()
    save_counting_frame()
    build(a.md, a.out, a.name, a.roll, a.course)
    print("wrote", a.out)
