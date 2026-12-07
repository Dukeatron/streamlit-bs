"""Drives the real Streamlit app through each of its states, with a fake LLM."""
import pytest
from streamlit.testing.v1 import AppTest

from concierge import bot, config, llm


@pytest.fixture
def app(monkeypatch):
    def run(answer="Checkout is at 11:00 AM.", error=None):
        def fake(prompt, message):
            if error:
                raise llm.LLMError(error)
            return answer, "fake-model"
        original = bot.Concierge.__init__
        monkeypatch.setattr(bot.Concierge, "__init__", lambda self: original(self, generate=fake))
        import streamlit as st
        st.cache_resource.clear()
        at = AppTest.from_file("../app.py", default_timeout=60).run()
        assert not at.exception
        return at
    return run


def page(at):
    return " ".join([*(m.value for m in at.markdown), *(t.value for t in at.text), *(c.value for c in at.caption),
                     *(e.value for e in at.error), *(h.proto.body for h in at.get("html"))])


def test_empty_state(app):
    at = app()
    assert "Typical questions (illustrative)" in page(at) and "fictional" in page(at)
    assert any(b.label == "What time is checkout?" for b in at.button)


def test_answer_shows_sources(app):
    at = app().chat_input[0].set_value("What time is checkout?").run()
    assert not at.exception
    assert "Checkout is at 11:00 AM." in page(at) and "checkin-checkout-policy.pdf" in page(at)
    assert at.expander[0].label == "Sources (4)"


def test_example_button_asks_the_question_once(app):
    at = app()
    next(b for b in at.button if b.label == "What time is checkout?").click().run()
    assert not at.exception
    assert len(at.session_state.history) == 1 and "Checkout is at 11:00 AM." in page(at)


def test_off_topic_does_not_mention_the_front_desk(app):
    at = app().chat_input[0].set_value("What's the weather tomorrow?").run()
    assert config.OFF_TOPIC_MESSAGE in page(at) and not at.expander
    assert "Passed to the front desk" not in page(at) and "contact the front desk" not in page(at)


def test_gate_decline(app):
    at = app().chat_input[0].set_value("Do you have a tennis court?").run()
    assert "I don&#x27;t have that information" in page(at) and "was not called" in page(at)


def test_small_talk_has_no_sources(app):
    at = app().chat_input[0].set_value("hello").run()
    assert not at.exception
    assert "welcome to Hotel Aurelia Grand" in page(at) and not at.expander


def test_llm_decline(app):
    at = app(config.DECLINE_MESSAGE).chat_input[0].set_value("What time is checkout?").run()
    assert "I don&#x27;t have that information" in page(at) and "did not find the answer" in page(at)


def test_llm_failure_shows_the_hotel_documents(app):
    at = app(error="limit reached").chat_input[0].set_value("How do I connect to the Wi-Fi?").run()
    assert not at.exception and not at.error
    assert "AureliaGuest" in page(at) and "Dial 0" in page(at) and "limit reached" in page(at)


def test_llm_failure_never_shows_a_weak_match(app, monkeypatch):
    monkeypatch.setattr(config, "FALLBACK_THRESHOLD", 1.01)
    at = app(error="limit reached").chat_input[0].set_value("How do I connect to the Wi-Fi?").run()
    assert "dial 0" in at.error[0].value and "documents say" not in page(at)


def test_error_state(app, monkeypatch):
    def broken(self, question):
        raise RuntimeError("no index")
    monkeypatch.setattr(bot.Concierge, "ask", broken)
    at = app().chat_input[0].set_value("What time is checkout?").run()
    assert not at.exception
    assert "dial 0" in at.error[0].value and "no index" in page(at)


def test_history_and_reset(app):
    at = app().chat_input[0].set_value("What time is checkout?").run()
    at = at.chat_input[0].set_value("Where is the nearest pharmacy?").run()
    assert len(at.session_state.history) == 2
    next(b for b in at.button if b.label == "Start a new conversation").click().run()
    assert at.session_state.history == [] and "Typical questions (illustrative)" in page(at)
