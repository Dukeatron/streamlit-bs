"""Step 1a - Clean the hotel's PDFs.

Extract text, strip headers/footers/page numbers, keep only the latest version of each
document, and standardise times and prices.
"""
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

HEADING_RATIO = 1.15    # text this much larger than the body text is a heading
MARGIN_POINTS = 60      # headers and footers live this close to the page edge


@dataclass
class Section:
    title: str
    blocks: list[tuple[str, str]] = field(default_factory=list)  # (kind, text); kind = text | table


@dataclass
class Document:
    file: str
    title: str
    doc_id: str
    effective: str          # ISO date, so plain string comparison sorts correctly
    pages: int
    sections: list[Section]


# --- Standardising times and prices ------------------------------------------------------

def _clock(hour: int, minute: int, meridiem: str) -> str:
    return f"{hour}:{minute:02d} {meridiem.upper()}"


def _time_range(m: re.Match) -> str:
    h1, m1, h2, m2 = int(m[1]), int(m[2] or 0), int(m[3]), int(m[4] or 0)
    end = m[5].lower() + "m"
    # "7-11am" means 7 AM to 11 AM, but "10-2pm" means 10 AM to 2 PM.
    crosses_noon = (h1 % 12, m1) > (h2 % 12, m2)
    start = {"am": "pm", "pm": "am"}[end] if crosses_noon else end
    return f"{_clock(h1, m1, start)} to {_clock(h2, m2, end)}"


def _time_24h(m: re.Match) -> str:
    hour = int(m[1])
    return _clock(hour % 12 or 12, int(m[2]), "pm" if hour >= 12 else "am")


def standardise(text: str) -> str:
    """Rewrite every time as '7:00 AM' and every price as 'INR 1,500'."""
    text = re.sub(r"\b12 noon\b", "12:00 PM", text, flags=re.I)
    text = re.sub(r"\b(1[0-2]|[1-9])(?:[:.]([0-5]\d))?\s*[-–]\s*(1[0-2]|[1-9])(?:[:.]([0-5]\d))?\s*([ap])\.?m\b\.?",
                  _time_range, text, flags=re.I)
    text = re.sub(r"\b(1[0-2]|0?[1-9])(?:[:.]([0-5]\d))?\s*([ap])m\b",
                  lambda m: _clock(int(m[1]), int(m[2] or 0), m[3] + "m"), text, flags=re.I)
    text = re.sub(r"\b([01]\d|2[0-3]):([0-5]\d)\b(?!\s*[AP]M)(?:\s*(?:hrs|hours))?", _time_24h, text)
    text = re.sub(r"(?:\bRs\.?|\bINR|₹)\s*(\d[\d,]*)(?:/-)?",
                  lambda m: f"INR {int(m[1].replace(',', '')):,}" + ("," if m[1].endswith(",") else ""),
                  text, flags=re.I)
    return text


# --- Extracting text from a PDF ----------------------------------------------------------

def _page_items(page) -> list[dict]:
    """Every line and table on a page, top to bottom, with headings marked by font size."""
    tables = page.find_tables()
    items = []
    for table in tables:
        rows = [" | ".join((cell or "").replace("\n", " ").strip() for cell in row) for row in table.extract()]
        items.append({"kind": "table", "top": table.bbox[1], "bottom": table.bbox[3], "text": "\n".join(rows), "size": 0})

    def outside_tables(obj):
        middle = (obj["top"] + obj["bottom"]) / 2
        return not any(t.bbox[1] <= middle <= t.bbox[3] for t in tables)

    for line in page.filter(outside_tables).extract_text_lines(return_chars=True):
        size = Counter(round(c["size"], 1) for c in line["chars"]).most_common(1)[0][0]
        items.append({"kind": "line", "top": line["top"], "bottom": line["bottom"], "text": line["text"].strip(), "size": size})
    return sorted(items, key=lambda i: i["top"])


def _strip_headers_and_footers(pages: list[list[dict]], heights: list[float]) -> list[list[dict]]:
    """Drop lines near the page edge that repeat on most pages (ignoring page numbers)."""
    def key(item):
        return re.sub(r"\d+", "#", item["text"])

    def in_margin(item, height):
        return item["kind"] == "line" and (item["top"] < MARGIN_POINTS or item["bottom"] > height - MARGIN_POINTS)

    counts = Counter()
    for items, height in zip(pages, heights):
        counts.update({key(i) for i in items if in_margin(i, height)})
    return [[i for i in items if not (in_margin(i, height) and counts[key(i)] > len(pages) / 2)]
            for items, height in zip(pages, heights)]


def read_pdf(path: Path) -> Document:
    with pdfplumber.open(path) as pdf:
        pages = [_page_items(p) for p in pdf.pages]
        heights = [float(p.height) for p in pdf.pages]
    pages = _strip_headers_and_footers(pages, heights)

    characters_per_size = Counter()
    for items in pages:
        for item in items:
            if item["kind"] == "line":
                characters_per_size[item["size"]] += len(item["text"])
    body = characters_per_size.most_common(1)[0][0]
    title_size = max(characters_per_size)

    title, doc_id, effective = "", "", ""
    sections: list[Section] = []
    paragraph: list[str] = []
    previous = None         # the previous line, to measure the gap between paragraphs

    def flush():
        if paragraph and sections:
            sections[-1].blocks.append(("text", standardise(" ".join(paragraph))))
        paragraph.clear()

    for items in pages:
        new_page = True
        for item in items:
            text = item["text"]
            if item["kind"] == "table":
                flush()
                if not sections:
                    raise ValueError(f"{path.name}: table found before the first heading")
                sections[-1].blocks.append(("table", standardise(text)))
                previous = None
            elif item["size"] == title_size:
                title = f"{title} {text}".strip()
            elif meta := re.match(r"Document ID: (\S+) +Effective: (\d{4}-\d\d-\d\d)", text):
                doc_id, effective = meta.groups()
            elif item["size"] >= body * HEADING_RATIO:
                if previous and previous["size"] == item["size"] and not paragraph and not sections[-1].blocks:
                    sections[-1].title += " " + text    # a heading that wrapped onto a second line
                else:
                    flush()
                    sections.append(Section(text))
                previous = item
            elif sections:
                gap = previous is not None and not new_page and item["top"] - previous["top"] > body * 1.9
                page_break_ends_paragraph = new_page and paragraph and paragraph[-1].endswith((".", "!", "?", ":"))
                if gap or page_break_ends_paragraph:
                    flush()
                paragraph.append(text)
                previous = item
            new_page = False
    flush()

    if not (title and doc_id and effective and sections):
        raise ValueError(f"{path.name}: missing title, 'Document ID / Effective' line, or headings")
    return Document(path.name, title, doc_id, effective, len(pages), sections)


# --- Keeping only the latest version -----------------------------------------------------

def keep_latest(documents: list[Document]) -> tuple[list[Document], list[Document]]:
    """Return (current, superseded): for each Document ID only the newest date is current."""
    newest: dict[str, Document] = {}
    for doc in documents:
        if doc.doc_id not in newest or doc.effective > newest[doc.doc_id].effective:
            newest[doc.doc_id] = doc
    current = [d for d in documents if newest[d.doc_id] is d]
    return current, [d for d in documents if newest[d.doc_id] is not d]


def load_documents(folder: Path) -> tuple[list[Document], list[Document]]:
    paths = sorted(folder.glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDFs in {folder}. Run: python scripts/make_pdfs.py")
    return keep_latest([read_pdf(p) for p in paths])
