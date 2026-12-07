import pytest

from concierge import scope


@pytest.mark.parametrize("question", [
    "What's the weather tomorrow?", "Who won the last cricket World Cup?", "Write me a Python function that sorts a list",
    "Can you book me a flight to London on Friday?", "tell me a joke", "what is bitcoin worth", "how much is an iphone",
    "solve 2x+3=7", "i hate biscuits", "grapes are tasty", "my grandma knits", "i got a new job", "i lost my job", "my boss is mean", "who is the manager of manchester united", "tell me about bill gates", "i love mangoes", "my name is Sam", "you are stupid", "football is boring", "who is elon musk", "how to make biryani",
])
def test_off_topic(question):
    assert scope.is_off_topic(question)


@pytest.mark.parametrize("question", [
    "fire", "there's a fire in my room", "help i'm bleeding", "my chest hurts", "i feel sick", "suicidal", "i overdosed", "gas leak",
    "earthquake", "my son is lost", "i've been robbed", "someone is following me", "i'm cold", "there are bugs in my bed",
    "i want my money back", "i hate this hotel", "i hate my room", "i cut my hand", "i want to speak with your boss", "my key doesn't work", "i got overcharged", "the safe is stuck", "i need a plumber", "can you wake me at six", "can i check in with a minor", "i left my jacket at the bar", "the remote has no batteries", "i was charged twice", "the food was disgusting", "can i have slippers", "my husband collapsed", "he's not breathing", "i want to die", "do you have a tennis court?", "is there a casino", "bring me ice", "somewhere to plug in my tesla?", "is it open?",
])
def test_guests_who_need_a_person_are_not_turned_away(question):
    assert not scope.is_off_topic(question)
