"""Step 1b - Split documents into chunks: at headings first, then ~220 tokens with 40 overlap."""
import re
from dataclasses import dataclass
from typing import Callable

from . import config
from .preprocess import Document, Section

CountTokens = Callable[[str], int]


@dataclass
class Chunk:
    id: str
    file: str           # file + section is the citation shown to the guest
    section: str
    title: str
    effective: str
    text: str
    tokens: int = 0

    @property
    def embedding_text(self) -> str:
        """What the embedding model reads. The headings give a short chunk its context."""
        return f"{self.title}: {self.section}\n{self.text}"

    @property
    def table_rows(self) -> list[str]:
        """Each table row with the section name, e.g. "Drinks: Local beer, 330 ml | INR 420"."""
        rows, in_table = [], False
        for line in self.text.split("\n"):
            is_row = " | " in line
            if is_row and in_table:     # the first row of a table is its column headings
                rows.append(f"{self.section}: {line}")
            in_table = is_row
        return rows

    @property
    def citation(self) -> str:
        return f"[{self.file}, {self.section}]"


def _sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)


def _overlap(text: str, count: CountTokens) -> str:
    """The last ~40 tokens of a chunk: whole sentences if they fit, otherwise whole words."""
    for pieces in (_sentences(text), text.split()):
        tail = ""
        for piece in reversed(pieces):
            candidate = f"{piece} {tail}".strip()
            if count(candidate) > config.CHUNK_OVERLAP:
                break
            tail = candidate
        if tail:
            return tail
    return ""


def split_section(section: Section, budget: int, count: CountTokens) -> list[str]:
    """Split one section into texts of at most `budget` tokens. Tables are never split."""
    whole = "\n".join(text for _, text in section.blocks)
    if count(whole) <= budget:
        return [whole]

    pieces = []
    for kind, text in section.blocks:
        pieces += [(kind, text)] if kind == "table" else [("text", s) for s in _sentences(text)]

    chunks, current, last_kind = [], "", None
    for kind, text in pieces:
        separator = "\n" if "table" in (kind, last_kind) else " "
        joined = f"{current}{separator}{text}" if current else text
        if current and count(joined) > budget:
            chunks.append(current)
            overlap = _overlap(current, count) if last_kind == "text" and kind == "text" else ""
            current = f"{overlap} {text}".strip()
        else:
            current = joined
        last_kind = kind
    return chunks + [current]


def chunk_document(doc: Document, count: CountTokens) -> list[Chunk]:
    chunks = []
    for section in doc.sections:
        heading_tokens = count(f"{doc.title}: {section.title}\n")
        for text in split_section(section, config.CHUNK_TOKENS - heading_tokens, count):
            chunk = Chunk(f"{doc.file}#{len(chunks) + 1}", doc.file, section.title, doc.title, doc.effective, text)
            chunk.tokens = count(chunk.embedding_text)
            if chunk.tokens + 2 > config.MODEL_MAX_TOKENS:      # + 2 for [CLS] and [SEP]
                raise ValueError(f"{chunk.id} ({section.title}) is {chunk.tokens} tokens; the embedding model "
                                 f"would cut it off at {config.MODEL_MAX_TOKENS}. Shorten that table or sentence.")
            chunks.append(chunk)
    return chunks
