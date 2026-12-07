import pytest

from concierge import config
from concierge.preprocess import Document, keep_latest, load_documents, standardise


@pytest.mark.parametrize("raw, expected", [
    ("open 7am", "open 7:00 AM"),
    ("until 6:30 pm.", "until 6:30 PM."),
    ("from 06:00 to 22:00 daily", "from 6:00 AM to 10:00 PM daily"),
    ("at 00:15", "at 12:15 AM"),
    ("6:30-10:30am", "6:30 AM to 10:30 AM"),
    ("7-11am", "7:00 AM to 11:00 AM"),
    ("10-2pm", "10:00 AM to 2:00 PM"),
    ("12-3pm", "12:00 PM to 3:00 PM"),
    ("12 noon to 3pm", "12:00 PM to 3:00 PM"),
    ("already 7:00 AM", "already 7:00 AM"),
    ("Rs. 5,000/- fee", "INR 5,000 fee"),
    ("Rs 1500", "INR 1,500"),
    ("₹450 each", "INR 450 each"),
    ("INR 500, refundable", "INR 500, refundable"),
    ("costs Rs. 400.", "costs INR 400."),
    ("24 hours, 11 kW, ages 5 to 12, floor 14", "24 hours, 11 kW, ages 5 to 12, floor 14"),
])
def test_standardise(raw, expected):
    assert standardise(raw) == expected
    assert standardise(expected) == expected    # running it twice changes nothing


def test_keep_latest_version_only():
    old, new, other = (Document(f, "T", i, d, 1, []) for f, i, d in
                       [("a.pdf", "X", "2024-01-01"), ("b.pdf", "X", "2026-01-01"), ("c.pdf", "Y", "2020-01-01")])
    assert keep_latest([old, new, other]) == ([new, other], [old])
    assert keep_latest([new, other, old]) == ([new, other], [old])


def test_real_documents_are_clean():
    current, superseded = load_documents(config.DOCUMENTS_DIR)
    assert [d.file for d in superseded] == ["pet-policy-2024.pdf"]
    assert len(current) == 11
    everything = "\n".join(t for d in current for s in d.sections for _, t in s.blocks)
    for leftover in ["Page 1 of", "SYNTHETIC DOCUMENT", "Document ID", "Rs.", "/-"]:
        assert leftover not in everything
    assert "INR 800 per dog" not in everything      # the old pet fee


def test_table_survives_extraction():
    current, _ = load_documents(config.DOCUMENTS_DIR)
    doc = next(d for d in current if d.file == "checkin-checkout-policy.pdf")
    section = next(s for s in doc.sections if s.title == "Late check-out")
    table = next(t for kind, t in section.blocks if kind == "table")
    assert "2:00 PM | INR 1,500" in table.splitlines()
