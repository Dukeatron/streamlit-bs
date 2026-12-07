"""Step 6 - The 30-query evaluation from Section 3.4. Safe to run again at any time.

    python scripts/evaluate.py

1. Measures retrieval and the relevance gate (no API key needed).
2. If GEMINI_API_KEY is set, asks the bot every question. Answers are saved as they arrive, so if
   the free tier runs out, running it again carries on from where it stopped.
3. Writes results/judging.csv. A group member fills in the 'correct' and 'grounded' columns (y/n).
4. Writes results/EVALUATION.md. Run it again after judging to fill in the last two metrics.
"""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from concierge import bot, config, llm
from concierge.chunking import Chunk, chunk_document
from concierge.preprocess import load_documents
from concierge.store import VectorStore, count_tokens

ANSWERS_FILE = config.RESULTS_DIR / "answers.json"
JUDGING_FILE = config.RESULTS_DIR / "judging.csv"
REPORT_FILE = config.RESULTS_DIR / "EVALUATION.md"
SECONDS_BETWEEN_CALLS = 5   # stay under the free tier's per-minute limit

TYPES = {"direct": "Direct fact", "two-part": "Two-part", "paraphrase-typo": "Paraphrase / typo",
         "out-of-scope": "Out of scope"}


# --- Metrics -----------------------------------------------------------------------------

def matches(chunk: Chunk, label: list[str]) -> bool:
    """A label is [file, section] or [file, section, text the chunk must contain]."""
    return (chunk.file, chunk.section) == tuple(label[:2]) and all(t in chunk.text for t in label[2:])


def is_hit(query: dict, chunks: list[Chunk]) -> bool:
    """Every part of the question must have at least one of its acceptable chunks retrieved."""
    return all(any(matches(c, label) for c in chunks for label in part) for part in query["labels"])


def in_scope(query: dict) -> bool:
    return query["type"] != "out-of-scope"


def gate_correct(query: dict, score: float, threshold: float) -> bool:
    return (score >= threshold) == in_scope(query)


def best_threshold(scored: list[tuple[dict, float]]) -> float:
    """The cut-off with the fewest errors. On a tie take the lowest: wrongly refusing a guest is
    worse, because the prompt rule is a second chance to decline but nothing undoes a refusal."""
    scores = sorted(s for _, s in scored)
    options = [(a + b) / 2 for a, b in zip(scores, scores[1:])]
    return max(options, key=lambda t: (sum(gate_correct(q, s, t) for q, s in scored), -t))


def leave_one_out(scored: list[tuple[dict, float]]) -> int:
    """Correct gate decisions when each query is judged by a threshold chosen without it."""
    return sum(gate_correct(q, s, best_threshold(scored[:i] + scored[i + 1:])) for i, (q, s) in enumerate(scored))


# --- Running the bot ---------------------------------------------------------------------

def fingerprint(question: str, sources) -> str:
    """Changes whenever anything that could change the answer changes, so old answers are not reused."""
    message = llm.with_context(question, [c for c, _ in sources])
    key = f"{config.GEMINI_MODEL}|{config.THRESHOLD}|{llm.PROMPT_V3}|{config.OFF_TOPIC_MESSAGE}|{message}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def collect_answers(queries, retrieved, concierge) -> dict[int, dict]:
    saved = {a["id"]: a for a in json.loads(ANSWERS_FILE.read_text())} if ANSWERS_FILE.exists() else {}
    answers, stopped = {}, False
    for q in queries:
        mark = fingerprint(q["question"], retrieved[q["id"]])
        if saved.get(q["id"], {}).get("fingerprint") == mark:
            answers[q["id"]] = saved[q["id"]]
            continue
        needs_llm = retrieved[q["id"]][0][1] >= config.THRESHOLD
        if needs_llm and (stopped or not llm.api_key()):
            continue
        reply = concierge.ask(q["question"])
        if reply.status == bot.ERROR:
            print(f"  Query {q['id']}: {reply.error}  Stopping here; run again to continue.")
            stopped = True
            continue
        answers[q["id"]] = {"id": q["id"], "fingerprint": mark, "status": reply.status, "answer": reply.text, "model": reply.model}
        ANSWERS_FILE.write_text(json.dumps(list(answers.values()), indent=1, ensure_ascii=False))
        if needs_llm:
            print(f"  Query {q['id']}: {reply.status}")
            time.sleep(SECONDS_BETWEEN_CALLS)
    ANSWERS_FILE.write_text(json.dumps(list(answers.values()), indent=1, ensure_ascii=False))
    return answers


def update_judging(queries, retrieved, answers) -> dict[int, dict]:
    """Write the sheet for human judging, keeping marks already given to an unchanged answer."""
    old = {}
    if JUDGING_FILE.exists():
        with JUDGING_FILE.open(newline="", encoding="utf-8-sig") as f:
            old = {(int(r["id"]), r["bot_answer"].replace("\r\n", "\n")): r for r in csv.DictReader(f)}
    rows = {}
    for q in queries:
        a = answers.get(q["id"])
        if not a or a["status"] != bot.ANSWERED:
            continue
        previous = old.get((q["id"], a["answer"]), {})
        rows[q["id"]] = {
            "id": q["id"], "question": q["question"], "expected_answer": q["expected"], "bot_answer": a["answer"],
            "correct": previous.get("correct", ""), "grounded": previous.get("grounded", ""), "judge": previous.get("judge", ""),
            "retrieved_chunks": "\n\n".join(f"{c.citation}\n{c.text}" for c, _ in retrieved[q["id"]])}
    if rows:
        with JUDGING_FILE.open("w", newline="", encoding="utf-8-sig") as f:     # utf-8-sig so Excel opens it properly
            writer = csv.DictWriter(f, fieldnames=list(next(iter(rows.values()))))
            writer.writeheader()
            writer.writerows(rows.values())
    return rows


def marks(rows, column: str) -> tuple[int, int]:
    """(number marked yes, number marked at all)"""
    given = [r[column].strip().lower()[:1] for r in rows if r[column].strip()]
    return given.count("y"), len(given)


# --- The report --------------------------------------------------------------------------

def result(n: int, total: int, target: int) -> str:
    return f"**{n / total:.0%}** ({n}/{total}) - {'meets target' if n / total >= target / 100 else 'BELOW TARGET'}"


def write_report(queries, retrieved, answers, rows, hits_150) -> str:
    scope = [q for q in queries if in_scope(q)]
    outside = [q for q in queries if not in_scope(q)]
    scored = [(q, retrieved[q["id"]][0][1]) for q in queries]
    hits = {q["id"]: is_hit(q, [c for c, _ in retrieved[q["id"]]]) for q in scope}
    complete = len(answers) == len(queries)

    # Decline accuracy of the whole bot (gate + prompt rule)
    pending = "Not measured yet: needs a Gemini API key" if not llm.api_key() else "Not measured yet: run again to finish"
    decline = correctness = groundedness = pending
    false_declines = wrong_answers = None
    if complete:
        declined = {i: a["status"] != bot.ANSWERED for i, a in answers.items()}
        false_declines = [q["id"] for q in scope if declined[q["id"]]]
        wrong_answers = [q["id"] for q in outside if not declined[q["id"]]]
        decline = result(len(queries) - len(false_declines) - len(wrong_answers), len(queries), 90)

        # Correctness: a refused in-scope question counts as wrong without needing a judge.
        scope_rows = [r for i, r in rows.items() if i in hits]
        yes, given = marks(scope_rows, "correct")
        correctness = (result(yes, len(scope), 85) if given == len(scope_rows)
                       else f"Waiting for a group member to judge ({given}/{len(scope_rows)} done)")
        yes, given = marks(rows.values(), "grounded")
        groundedness = (result(yes, given, 95) if rows and given == len(rows)
                        else f"Waiting for a group member to judge ({given}/{len(rows)} done)")

    n_hits = sum(hits.values())
    ids = lambda xs: ", ".join(f"#{x}" for x in xs) or "none"
    out = [
        "# Evaluation results", "",
        "Generated by `python scripts/evaluate.py`; do not edit by hand. Everything here was measured on the synthetic "
        "Hotel Aurelia Grand documents (a fictional hotel), so it may not carry over to a real hotel (assumption A5).", "",
        "| Metric | Target | Measured |", "|---|---|---|",
        f"| Retrieval hit@{config.TOP_K} | >= 90% | {result(n_hits, len(scope), 90)} |",
        f"| Correctness | >= 85% | {correctness} |",
        f"| Groundedness | >= 95% | {groundedness} |",
        f"| Decline accuracy (whole bot) | >= 90% | {decline} |", ""]
    if complete:
        models = sorted({a["model"] for a in answers.values() if a["model"]})
        out += [f"Valid questions wrongly refused: {ids(false_declines)}. Out-of-scope questions wrongly answered: {ids(wrong_answers)}. "
                f"Answering model, as reported by Google: {', '.join(models)}.", ""]

    out += ["## Retrieval by question type", "",
            "A two-part question is a hit only if the chunks for *both* parts are in the top 4.", "",
            "| Type | Hits |", "|---|---|"]
    for t, name in TYPES.items():
        group = [q for q in scope if q["type"] == t]
        if group:
            out.append(f"| {name} | {sum(hits[q['id']] for q in group)}/{len(group)} |")
    out += ["", f"Missed: {ids([i for i, h in hits.items() if not h])}. "
            f"The report says to test ~150-token chunks if retrieval is weak: that gives {hits_150}/{len(scope)}, "
            f"{'no better' if hits_150 <= n_hits else 'better'} than {n_hits}/{len(scope)} at {config.CHUNK_TOKENS}.", ""]

    out += ["## Setting the relevance-gate threshold", "",
            "These figures are for the gate alone, before the prompt rule gets its chance to decline.", "",
            "| Threshold | Correct decisions | Valid questions refused | Out-of-scope let through |", "|---|---|---|---|"]
    for t, name in [(config.STARTING_THRESHOLD, "starting value"), (config.THRESHOLD, "now in use")]:
        right = sum(gate_correct(q, s, t) for q, s in scored)
        refused = [q["id"] for q, s in scored if in_scope(q) and s < t]
        passed = [q["id"] for q, s in scored if not in_scope(q) and s >= t]
        out.append(f"| {t:.2f} ({name}) | {right}/{len(scored)} | {ids(refused)} | {ids(passed)} |")
    out += ["", f"The fewest errors on these 30 queries come from a threshold of {best_threshold(scored):.2f}. "
            f"Because it was chosen using the same queries it is scored on, that row is optimistic. When each query is "
            f"judged by a threshold chosen from the other 29 (leave-one-out), the gate gets **{leave_one_out(scored)}/{len(scored)}**.", ""]

    out += ["## Every query", "", f"| # | Type | Question | Best score | Hit@{config.TOP_K} | Outcome |", "|---|---|---|---|---|---|"]
    for q, score in scored:
        outcome = answers[q["id"]]["status"] if q["id"] in answers else "not run yet"
        hit = "-" if not in_scope(q) else "yes" if hits[q["id"]] else "**no**"
        out.append(f"| {q['id']} | {TYPES[q['type']]} | {q['question']} | {score:.3f} | {hit} | {outcome} |")
    text = "\n".join(out) + "\n"
    REPORT_FILE.write_text(text)
    return text


def main() -> None:
    queries = json.loads(config.QUERIES_FILE.read_text())
    store = VectorStore()
    for q in queries:       # a mistyped label would look like a retrieval failure, so check first
        for label in (label for part in q["labels"] for label in part):
            if not any(matches(c, label) for c in store.chunks):
                sys.exit(f"Query {q['id']}: label {label} matches no chunk")
    retrieved = {q["id"]: store.search(q["question"]) for q in queries}

    # The same questions with ~150-token chunks (Section 3.2)
    original, config.CHUNK_TOKENS = config.CHUNK_TOKENS, 150
    current, _ = load_documents(config.DOCUMENTS_DIR)
    small = VectorStore([c for d in current for c in chunk_document(d, count_tokens)])
    config.CHUNK_TOKENS = original
    hits_150 = sum(is_hit(q, [c for c, _ in small.search(q["question"])]) for q in queries if in_scope(q))

    config.RESULTS_DIR.mkdir(exist_ok=True)
    if not llm.api_key():
        print("GEMINI_API_KEY is not set: measuring retrieval and the gate only.")
    answers = collect_answers(queries, retrieved, bot.Concierge(store))
    rows = update_judging(queries, retrieved, answers)
    print(write_report(queries, retrieved, answers, rows, hits_150).split("## Retrieval")[0])
    if rows:
        print(f"Next: fill in 'correct' and 'grounded' (y/n) in {JUDGING_FILE.relative_to(config.ROOT)}, then run this again.")
    print(f"Full report: {REPORT_FILE.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
