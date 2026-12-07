import json

import pytest

from concierge import bot, config, smalltalk
from concierge.store import VectorStore


@pytest.fixture(scope="module")
def reply_to():
    knows = VectorStore().speller.knows
    return lambda message: smalltalk.reply_to(message, knows)


@pytest.mark.parametrize("message, expected", [
    ("hello", "Hello"), ("Hi!", "Hello"), ("helo", "Hello"), ("heyyyy there", "Hello"), ("Good morning", "Hello"), ("👋", "Hello"),
    ("how r u", "at your service"), ("Hi, how are you?", "at your service"),
    ("thanks!", "welcome"), ("thnks", "welcome"), ("thank you for your help", "welcome"),
    ("ok thanks bye", "Goodbye"), ("good night", "Goodbye"), ("no thanks", "Enjoy your stay"),
    ("who are you?", "automated assistant"), ("are you a bot", "automated assistant"),
    ("what can you do?", "dial 1"), ("help", "dial 1"), ("can I speak to a human please", "dial 0"), ("i want to speak with your boss", "dial 0"), ("i want to see the manager", "dial 0"), ("ok", "anything"),
])
def test_small_talk(reply_to, message, expected):
    assert expected in (reply_to(message) or "")


@pytest.mark.parametrize("message", [
    "hi, when is breakfast?", "thanks, when is checkout?", "help with luggage", "good restaurants", "evening tea",
    "how do you do laundry", "fine dining", "nothing works in my room", "good morning call", "help my room is on fire",
    "pool", "food", "fire", "rest", "spa",      # one letter from "cool", "good", "fine", "test"...
])
def test_real_questions_are_not_small_talk(reply_to, message):
    assert reply_to(message) is None


def test_no_evaluation_query_is_small_talk(reply_to):
    assert not any(reply_to(q["question"]) for q in json.loads(config.QUERIES_FILE.read_text()))


def test_bot_does_not_search_or_call_the_llm():
    def fail(*args):
        raise AssertionError("the LLM was called")
    reply = bot.Concierge(generate=fail).ask("Hello")
    assert reply.status == bot.SMALL_TALK and reply.sources == [] and not reply.declined
