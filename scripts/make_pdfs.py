"""Turn data/source/*.md into the hotel's PDFs in data/documents/.

These are the synthetic documents the bot reads. Edit the .md files, then run:
    python scripts/make_pdfs.py && python scripts/build_index.py
"""
import re
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
SOURCE, OUTPUT = ROOT / "data" / "source", ROOT / "data" / "documents"
NAVY, GOLD = colors.HexColor("#0B1320"), colors.HexColor("#9C7A3C")

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=16, spaceAfter=10)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=10, leading=13, spaceAfter=0)
HEAD = ParagraphStyle("head", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=18,
                      textColor=NAVY, spaceBefore=14, spaceAfter=6)
TITLE = ParagraphStyle("title", parent=HEAD, fontName="Times-Bold", fontSize=26, leading=32, spaceBefore=0)


def canvas_for(title: str):
    class NumberedCanvas(Canvas):
        """Adds the header and 'Page x of y' footer, which needs the final page count."""
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.saved = []

        def showPage(self):
            self.saved.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            for number, state in enumerate(self.saved, 1):
                self.__dict__.update(state)
                self.setFont("Helvetica", 8)
                self.setFillColor(GOLD)
                self.drawString(62, A4[1] - 40, "HOTEL AURELIA GRAND - SYNTHETIC DOCUMENT, FICTIONAL HOTEL")
                self.drawString(62, 34, title)
                self.drawRightString(A4[0] - 62, 34, f"Page {number} of {len(self.saved)}")
                super().showPage()
            super().save()
    return NumberedCanvas


def make_table(lines: list[str], width: float) -> Table:
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in lines]
    header = [[Paragraph(f"<b>{escape(c)}</b>", CELL) for c in rows[0]]]
    body = [[Paragraph(escape(c), CELL) for c in row] for row in rows[1:]]
    longest = [max(len(r[i]) for r in rows) + 4 for i in range(len(rows[0]))]
    return Table(header + body, colWidths=[width * n / sum(longest) for n in longest], spaceAfter=12, style=TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F4EEDF")),
        ("VALIGN", (0, 0), (-1, -1), "TOP")]))


def make_pdf(path: Path) -> None:
    front, *sections = re.split(r"^## ", path.read_text(), flags=re.M)
    meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
    doc = SimpleDocTemplate(str(OUTPUT / f"{path.stem}.pdf"), pagesize=A4, leftMargin=62, rightMargin=62,
                            topMargin=72, bottomMargin=72, title=meta["title"], invariant=1)
    story = [Paragraph(escape(meta["title"]), TITLE),
             Paragraph(f"Document ID: {meta['doc_id']} &nbsp; Effective: {meta['effective']}", BODY)]
    for section in sections:
        heading, _, body = section.partition("\n")
        parts = [Paragraph(escape(heading.strip()), HEAD)]
        for block in re.split(r"\n\s*\n", body.strip()):
            lines = block.strip().splitlines()
            parts.append(make_table(lines, doc.width) if lines[0].startswith("|") else Paragraph(escape(" ".join(lines)), BODY))
        # Keep a heading with its first paragraph, and keep table sections on one page.
        has_table = any(isinstance(p, Table) for p in parts)
        story += [KeepTogether(parts)] if has_table else [KeepTogether(parts[:2]), *parts[2:]]
    doc.build(story, canvasmaker=canvas_for(meta["title"]))


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sources = sorted(SOURCE.glob("*.md"))
    for source in sources:
        make_pdf(source)
    print(f"Wrote {len(sources)} PDFs to {OUTPUT.relative_to(ROOT)}/")
