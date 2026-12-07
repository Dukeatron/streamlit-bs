import numpy as np
import pytest

from concierge import bot, config, llm
from concierge.store import VectorStore, embed, embedder


@pytest.fixture(scope="module")
def store():
    return VectorStore()


class FakeLLM:
    def __init__(self, answer="Checkout is at 11:00 AM.", error=None):
        self.answer, self.error, self.calls = answer, error, []

    def __call__(self, prompt, message):
        self.calls.append((prompt, message))
        if self.error:
            raise llm.LLMError(self.error)
        return self.answer, "fake-model"


def test_embeddings_match_the_design():
    vectors = embed(["When is breakfast?", "x " * 50])
    assert vectors.shape == (2, 384)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)      # so inner product = cosine
    assert embedder().max_seq_length == config.MODEL_MAX_TOKENS


def test_search_returns_four_best_first(store):
    results = store.search("What time is checkout?")
    scores = [s for _, s in results]
    assert len(results) == 4 and scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("question, section", [
    ("How much does it cost to bring my dog?", "Pet fees and deposit"), ("how much is a beer", "Drinks"),
    ("how much is a burger", "Salads and sandwiches"), ("how much to wash a shirt", "Laundry and dry cleaning"),
    ("how much does it cost to get a facial", "Spa treatments and prices"),
])
def test_price_questions_pass_the_gate_and_find_the_price(store, question, section):
    results = store.search(question)
    assert results[0][1] >= config.THRESHOLD and section in [c.section for c, _ in results]


@pytest.mark.parametrize("question", ["where i can sleep?", "where can I sleep tonight", "wher can i slep", "i want to sleep"])
def test_sleep_questions_lead_to_rooms_not_the_bar(store, question):
    results = store.search(question)
    assert results[0][0].file == "rooms-and-suites.pdf" and results[0][1] >= config.FALLBACK_THRESHOLD
    assert not {c.section for c, _ in results} & {"Drinks", "Restaurants and bars at a glance", "Lantern Bar"}


def test_search_never_repeats_a_chunk(store):
    for q in ["room service drinks", "spa massage prices", "how much is laundry"]:
        assert len({c.id for c, _ in store.search(q)}) == 4


def test_answer_uses_v3_prompt_and_retrieved_chunks(store):
    fake = FakeLLM()
    reply = bot.Concierge(store, fake).ask("What time is checkout?")
    assert reply.status == bot.ANSWERED and reply.text == fake.answer and len(reply.sources) == 4
    prompt, message = fake.calls[0]
    assert prompt == llm.PROMPT_V3
    assert all(c.citation in message and c.text in message for c, _ in reply.sources)


def test_gate_declines_without_calling_the_llm(store):
    fake = FakeLLM()
    reply = bot.Concierge(store, fake).ask("Do you have a tennis court?")
    assert reply.status == bot.DECLINED_BY_GATE and reply.text == config.DECLINE_MESSAGE
    reply = bot.Concierge(store, fake).ask("Who won the last cricket World Cup?")
    assert reply.status == bot.OFF_TOPIC and reply.text == config.OFF_TOPIC_MESSAGE and reply.declined
    assert fake.calls == []


def test_gate_boundary(store, monkeypatch):
    score = store.search("What time is checkout?")[0][1]
    monkeypatch.setattr(config, "THRESHOLD", score)
    assert bot.Concierge(store, FakeLLM()).ask("What time is checkout?").status == bot.ANSWERED
    monkeypatch.setattr(config, "THRESHOLD", score + 0.001)
    assert bot.Concierge(store, FakeLLM()).ask("What time is checkout?").status == bot.DECLINED_BY_GATE


def test_off_topic_question_declined_by_the_llm_is_not_sent_to_reception(store, monkeypatch):
    monkeypatch.setattr(config, "THRESHOLD", 0)
    reply = bot.Concierge(store, FakeLLM(config.DECLINE_MESSAGE)).ask("Tell me a joke")
    assert reply.status == bot.OFF_TOPIC and "front desk" not in reply.text


def test_llm_decline_is_recognised(store):
    for text in [config.DECLINE_MESSAGE, f'"{config.DECLINE_MESSAGE}"', config.DECLINE_MESSAGE.replace("'", "’") + "\n"]:
        assert bot.Concierge(store, FakeLLM(text)).ask("What time is checkout?").status == bot.DECLINED_BY_LLM


def test_partial_answer_is_not_a_decline():
    assert not bot.is_decline(f"The pool closes at 10:00 PM. {config.DECLINE_MESSAGE}")


def test_llm_failure_becomes_an_error_reply(store):
    reply = bot.Concierge(store, FakeLLM(error="limit reached")).ask("What time is checkout?")
    assert reply.status == bot.ERROR and reply.error == "limit reached" and not reply.declined


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="GEMINI_API_KEY"):
        llm.generate("p", "m")


def test_empty_question_is_rejected(store):
    with pytest.raises(ValueError):
        bot.Concierge(store, FakeLLM()).ask("   ")


def test_outdated_policy_is_not_searchable(store):
    assert all(c.file != "pet-policy-2024.pdf" for c in store.chunks)


def test_v3_prompt_is_the_one_in_the_report():
    assert llm.PROMPT_V3 == '''You are the concierge assistant for Hotel Aurelia Grand.
- Use ONLY the retrieved context.
- Cite [file, section] after each fact.
- If the answer is not in the context, reply exactly:
  "I don't have that information. Please contact the front desk (dial 0)."
- Be brief and polite.'''
