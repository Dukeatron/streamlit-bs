import pytest

from concierge import config
from concierge.chunking import Chunk, _overlap, chunk_document, split_section
from concierge.preprocess import Document, Section, load_documents
from concierge.store import count_tokens


def words(text):
    return len(text.split())


LONG = " ".join(f"Sentence number {i} has exactly seven words." for i in range(60))


def test_short_section_stays_whole():
    assert split_section(Section("S", [("text", "One."), ("table", "a | b")]), 50, words) == ["One.\na | b"]


def test_long_section_is_split_with_overlap_and_loses_nothing():
    chunks = split_section(Section("S", [("text", LONG)]), 100, words)
    assert len(chunks) > 1
    assert all(words(c) <= 100 for c in chunks)
    assert all(f"number {i} has" in " ".join(chunks) for i in range(60))
    for before, after in zip(chunks, chunks[1:]):
        shared = _overlap(before, words)
        assert 0 < words(shared) <= config.CHUNK_OVERLAP and after.startswith(shared)


def test_overlap_falls_back_to_words_when_the_last_sentence_is_long():
    assert words(_overlap("word " * 100, words)) == config.CHUNK_OVERLAP


def test_table_is_never_split():
    table = "\n".join(f"dish {i} | {i}" for i in range(20))
    chunks = split_section(Section("S", [("text", LONG), ("table", table)]), 100, words)
    assert sum(table in c for c in chunks) == 1


def test_table_rows_leave_out_headings_and_text():
    c = Chunk("id", "f", "Drinks", "t", "2026-01-01", "Served all day.\nItem | Price\nBeer | INR 420\nTea | INR 200\nDial 6.")
    assert c.table_rows == ["Drinks: Beer | INR 420", "Drinks: Tea | INR 200"]


def test_oversized_table_fails_loudly():
    table = "\n".join(f"dish {i} | {i}" for i in range(300))
    doc = Document("f.pdf", "T", "X", "2026-01-01", 1, [Section("S", [("table", table)])])
    with pytest.raises(ValueError, match="cut it off"):
        chunk_document(doc, words)


def test_every_real_chunk_fits_the_embedding_model():
    current, _ = load_documents(config.DOCUMENTS_DIR)
    chunks = [c for d in current for c in chunk_document(d, count_tokens)]
    assert 90 <= len(chunks) <= 130
    assert max(c.tokens for c in chunks) <= config.CHUNK_TOKENS
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_section_respects_budget_with_real_tokenizer():
    doc = Document("f.pdf", "Title", "X", "2026-01-01", 1, [Section("Heading", [("text", LONG)])])
    assert all(c.tokens <= config.CHUNK_TOKENS for c in chunk_document(doc, count_tokens))
