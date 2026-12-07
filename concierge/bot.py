"""Steps 2 to 4 joined together: question in, reply out."""
import logging
from dataclasses import dataclass, field

from . import config, llm, scope, smalltalk
from .chunking import Chunk
from .store import VectorStore

ANSWERED = "answered"
DECLINED_BY_GATE = "declined by gate"       # best score below the threshold; the LLM was not called
DECLINED_BY_LLM = "declined by prompt rule"  # the LLM found no answer in the context
OFF_TOPIC = "declined as off-topic"           # nothing to do with the hotel, so no mention of the front desk
SMALL_TALK = "small talk"                    # a greeting or similar; no search and no LLM call
ERROR = "error"


@dataclass
class Reply:
    status: str
    text: str
    sources: list[tuple[Chunk, float]] = field(default_factory=list)
    model: str = ""
    error: str = ""

    @property
    def declined(self) -> bool:
        return self.status in (DECLINED_BY_GATE, DECLINED_BY_LLM, OFF_TOPIC)

    @property
    def best_score(self) -> float:
        return self.sources[0][1] if self.sources else 0.0


def is_decline(text: str) -> bool:
    """True if the whole reply is the fixed decline line, allowing for quotes and spacing."""
    def plain(s: str) -> str:
        return " ".join(s.replace("’", "'").split()).strip("\"'*. “”").lower()
    return plain(text) == plain(config.DECLINE_MESSAGE)


class Concierge:
    def __init__(self, store: VectorStore | None = None, generate=llm.generate):
        self.store = store or VectorStore()
        self.generate = generate

    def ask(self, question: str) -> Reply:
        question = question.strip()
        if not question:
            raise ValueError("The question is empty.")
        if chat := smalltalk.reply_to(question, self.store.speller.knows):
            return Reply(SMALL_TALK, chat)
        sources = self.store.search(question)

        # Relevance gate: nothing similar enough, so decline without calling the LLM.
        if not sources or sources[0][1] < config.THRESHOLD:
            return self._decline(DECLINED_BY_GATE, question, sources)

        message = llm.with_context(question, [chunk for chunk, _ in sources])
        try:
            text, model = self.generate(llm.PROMPT_V3, message)
        except llm.LLMError as e:
            logging.getLogger(__name__).warning("Gemini failed on %r: %s", question, e)     # shows in the terminal
            return Reply(ERROR, "", sources, error=str(e))
        if is_decline(text):
            return self._decline(DECLINED_BY_LLM, question, sources, model)
        return Reply(ANSWERED, text, sources, model)

    @staticmethod
    def _decline(status: str, question: str, sources, model: str = "") -> Reply:
        if scope.is_off_topic(question):
            return Reply(OFF_TOPIC, config.OFF_TOPIC_MESSAGE, sources, model)
        return Reply(status, config.DECLINE_MESSAGE, sources, model)
