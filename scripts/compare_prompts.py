"""Run prompts v1, v2 and v3 on the same three questions and save the real outputs (Section 2A).

    python scripts/compare_prompts.py        (needs GEMINI_API_KEY; makes 9 calls)

The relevance gate is switched off here so that only the prompts differ. v1 says nothing about
context, so it is given none.
"""
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concierge import config, llm
from concierge.store import VectorStore

QUESTIONS = [
    ("How much is late checkout until 2pm?", "the documents answer this: INR 1,500"),
    ("Do you have a tennis court?", "sounds like a hotel question, but the documents do not say"),
    ("What's the weather tomorrow?", "out of scope"),
]
PROMPTS = [("v1", llm.PROMPT_V1, False), ("v2", llm.PROMPT_V2, True), ("v3", llm.PROMPT_V3, True)]
OUTPUT = config.RESULTS_DIR / "prompt_comparison.md"

if __name__ == "__main__":
    store = VectorStore()
    models, body = set(), []
    for question, note in QUESTIONS:
        chunks = [c for c, _ in store.search(question)]
        body += [f"## \"{question}\"", "", f"*Why we chose it: {note}.*", ""]
        for name, prompt, use_context in PROMPTS:
            try:
                answer, model = llm.generate(prompt, llm.with_context(question, chunks) if use_context else question)
            except llm.LLMError as e:
                sys.exit(f"{name} on '{question}' failed: {e}\nNothing was saved. Run again when this is fixed.")
            models.add(model)
            quoted = "\n".join(f"> {line}" for line in answer.splitlines())
            body += [f"**{name}**", "", quoted, ""]
            print(f"{name} | {question}\n{answer}\n")
            time.sleep(5)
    head = ["# Prompt v1, v2 and v3 on the same three questions", "",
            f"Real, unedited outputs recorded on {date.today()} by `scripts/compare_prompts.py`. "
            f"Model, as reported by Google: {', '.join(sorted(models))}. Hotel Aurelia Grand is fictional.", ""]
    config.RESULTS_DIR.mkdir(exist_ok=True)
    OUTPUT.write_text("\n".join(head + body))
    print(f"Saved to {OUTPUT.relative_to(config.ROOT)}")
