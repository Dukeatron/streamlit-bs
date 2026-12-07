import pytest

from concierge import config
from concierge.spelling import distance
from concierge.store import VectorStore


@pytest.fixture(scope="module")
def store():
    return VectorStore()


def test_distance():
    assert distance("spa", "spa", 2) == 0
    assert distance("hotle", "hotel", 2) == 1       # two letters swapped is one change
    assert distance("chekout", "checkout", 2) == 1
    assert distance("pool", "breakfast", 2) > 2


@pytest.mark.parametrize("typed, fixed", [
    ("wen is brekfast", "when is breakfast"), ("wat tym is chekout", "what time is checkout"),
    ("airprot shutle cost", "airport shuttle cost"), ("gym opning hors", "gym opening hours"),
    ("rom servise menue", "room service menu"), ("is ther a spaa", "is there a spa"),
])
def test_typos_are_fixed(store, typed, fixed):
    assert store.speller.fix(typed) == fixed


@pytest.mark.parametrize("question", [
    "What time is checkout?", "somewhere to plug in my tesla?", "Is the Wi-Fi free?", "Are there any restaurant timings?", "Who won the last cricket World Cup?",
    "Write me a Python function that sorts a list", "Do you have a tennis court?", "Late checkout until 2pm, INR 1,500?",
])
def test_correct_spelling_is_left_alone(store, question):
    assert store.speller.fix(question) == question


@pytest.mark.parametrize("typed, section", [
    ("wen is brekfast", "When is breakfast served and what does it cost?"), ("wat tym is chekout", "Standard check-out"),
    ("lugage storage", "Luggage storage"), ("hwo do i conect to wify", "How do I connect to the Wi-Fi?"),
])
def test_typos_reach_the_right_chunk(store, typed, section):
    results = store.search(typed)
    assert results[0][1] >= config.THRESHOLD and section in [c.section for c, _ in results]


def test_out_of_scope_with_typos_is_still_declined(store):
    for q in ["wats teh wether tomorow", "who won teh crickt world cup", "tel me a jok"]:
        assert store.search(q)[0][1] < config.THRESHOLD
