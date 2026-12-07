"""Step 0 - Reply to greetings, thanks and the like, which the hotel's documents cannot answer.

Only a message that is *entirely* small talk is caught: "hi, when is breakfast?" is still searched.
The replies are fixed, so there is no LLM call and nothing can be invented.
"""
import re
from typing import Callable

from .spelling import distance

TOPICS = "check-in and check-out, Wi-Fi, dining, the pool and spa, pets, parking, or getting to the airport"

GREETING = f"Hello, and welcome to Hotel Aurelia Grand. How may I help? You can ask me about {TOPICS}."

# (what the guest might say, our reply). If a message contains several, the earliest here wins.
INTENTS = [
    (r"(can|could|may) i (talk|speak) (to|with) (a |an |the |your )?(human|person in charge|person|someone in charge|someone|somebody|staff|manager|supervisor|boss|owner|agent|front desk|reception)"
     r"|(talk|speak) (to|with) (a |an |the |your )?(human|person in charge|person|someone in charge|someone|somebody|staff|manager|supervisor|boss|owner|agent|front desk|reception)"
     r"|i (want|need|would like|wanna) (to )?((talk|speak) (to|with) |see )?(a |an |the |your )?(human|person in charge|person|someone in charge|staff|manager|supervisor|boss|owner|agent)",
     "Of course. Please dial 0 from your room to reach the front desk, which is open 24 hours."),
    (r"help|help me|i need (some )?help|i have a question|(can|could) (you|i) (help|ask)( me)?( you)?( something| a question)?"
     r"|what (can|do) you (do|know)|what can i ask( you)?|how (can|do) you help( me)?|how does this work",
     f"I can answer questions about your stay, such as {TOPICS}. If you would rather speak to a person, dial 0. "
     "In an emergency, dial 1."),
    (r"who are you|what are you|what is your name|are you (a |an )?(bot|robot|chatbot|ai|human|real|real person|person)"
     r"|are you (there|real)|is (anyone|anybody|someone) (there|here)",
     f"I'm the Always-On Concierge, Hotel Aurelia Grand's automated assistant. You can ask me about {TOPICS}."),
    (r"how are you( doing| today)*|how is it going|how do you do|what is up|how have you been",
     "I'm at your service, thank you for asking. How may I help with your stay?"),
    (r"bye|bye bye|goodbye|good bye|good night|goodnight|see you( later| soon)?|take care|have a (good|nice|great) (day|night|evening|one)",
     "Goodbye, and enjoy your stay at Hotel Aurelia Grand."),
    (r"no (thanks|thank you)|that is (all|it)|nothing else|no that is (all|it)",
     "Very good. Enjoy your stay, and ask me any time."),
    (r"thanks|thank you|cheers|much appreciated|i appreciate it",
     "You're very welcome. Is there anything else I can help with?"),
    (r"sorry|my bad|never mind|nevermind",
     "No trouble at all. How may I help with your stay?"),
    (r"hi|hello|hey|hiya|howdy|greetings|namaste|good (morning|afternoon|evening|day)|morning|evening|afternoon|nice to meet you",
     GREETING),
    (r"ok|okay|k|great|cool|nice|perfect|awesome|wonderful|lovely|got it|i see|alright|all right|sounds good|fine|good"
     r"|yes|yeah|yep|sure|no|nope|nah|that is (great|good|helpful)|nothing|you are (great|helpful|awesome)|lol|haha|test|testing",
     "Is there anything I can help you with? Just ask me about your stay."),
]

SHORT_FORMS = {"hru": "how are you", "hw": "how", "r": "are", "u": "you", "ur": "your", "thx": "thanks", "thnx": "thanks",
               "tnx": "thanks", "thanx": "thanks", "thankyou": "thank you", "ty": "thank you", "tysm": "thank you",
               "gm": "good morning", "gn": "good night", "cya": "see you", "heya": "hey", "yo": "hey", "sup": "what is up",
               "wassup": "what is up", "whatsup": "what is up", "hola": "hello", "kk": "ok", "gud": "good", "nite": "night", "hlo": "hello", "hlw": "hello", "hy": "hi", "hai": "hi", "hii": "hi", "heyy": "hey",
               "whats": "what is", "what's": "what is", "hows": "how is", "how's": "how is", "that's": "that is",
               "thats": "that is", "i'd": "i would", "who're": "who are", "you're": "you are"}

# Polite extras that do not change the meaning.
FILLER = r"there|please|pls|sir|madam|maam|ma'am|dear|friend|everyone|all|again|concierge|team|so much|very much|a lot|lots|and|so|then|now|oh|well|just"
THANKS_FOR = r" for (your|the|all your|all the) (help|info|information)| for (that|everything)"

_PATTERNS = [(re.compile(rf"(?:^| )(?:{said})(?= |$)"), reply) for said, reply in INTENTS]
_ALL = re.compile("(?:(?:%s)(?: |$))+" % "|".join([*(f"(?:{said})" for said, _ in INTENTS), FILLER]))
_VOCABULARY = {w for said, _ in INTENTS for w in re.findall(r"[a-z]{4,}", said)} | set(re.findall(r"[a-z]{4,}", FILLER))


def _word(word: str, is_real_word: Callable[[str], bool]) -> str:
    word = re.sub(r"(.)\1{2,}", r"\1", word)        # "hiiii" -> "hi"
    if word in SHORT_FORMS:
        return SHORT_FORMS[word]
    # Never change a real word: "pool", "food" and "fire" are one letter from "cool", "good" and "fine".
    if len(word) < 4 or word in _VOCABULARY or is_real_word(word):
        return word
    # "helo" -> "hello". Sorted so that a tie always gives the same answer.
    return next((v for v in sorted(_VOCABULARY) if v[0] == word[0] and distance(word, v, 1) <= 1), word)


def reply_to(message: str, is_real_word: Callable[[str], bool]) -> str | None:
    """Our reply if the whole message is small talk, otherwise None."""
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", message.lower().replace("’", "'"))
    if not words:       # only emoji or punctuation
        return GREETING
    text = " ".join(_word(w, is_real_word) for w in words)
    text = re.sub(f"(?:{THANKS_FOR})(?= |$)", "", text)
    if not _ALL.fullmatch(text):
        return None
    return next((reply for pattern, reply in _PATTERNS if pattern.search(text)), None)
