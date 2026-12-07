import json
from collections import Counter

import evaluate
from concierge import bot, config
from concierge.chunking import Chunk

IN, OUT = {"type": "direct"}, {"type": "out-of-scope"}


def chunk(file, section, text=""):
    return Chunk("id", file, section, "t", "2026-01-01", text)


def test_query_set_matches_the_plan():
    queries = json.loads(config.QUERIES_FILE.read_text())
    assert Counter(q["type"] for q in queries) == {"direct": 15, "two-part": 5, "paraphrase-typo": 5, "out-of-scope": 5}
    assert all(bool(q["labels"]) == evaluate.in_scope(q) for q in queries)


def test_two_part_hit_needs_both_parts():
    q = {"labels": [[["a", "1"], ["a", "2"]], [["b", "1"]]]}
    assert evaluate.is_hit(q, [chunk("a", "2"), chunk("b", "1")])
    assert not evaluate.is_hit(q, [chunk("a", "1"), chunk("a", "2")])


def test_label_can_require_text():
    assert evaluate.matches(chunk("a", "1", "open at 9"), ["a", "1", "at 9"])
    assert not evaluate.matches(chunk("a", "1", "open at 8"), ["a", "1", "at 9"])


def test_best_threshold():
    assert evaluate.best_threshold([(IN, 0.8), (IN, 0.6), (OUT, 0.4), (OUT, 0.1)]) == 0.5


def test_marks():
    rows = [{"c": "y"}, {"c": "Yes "}, {"c": "n"}, {"c": ""}]
    assert evaluate.marks(rows, "c") == (2, 3)


def test_judging_marks_survive_a_rerun_but_not_a_changed_answer(tmp_path, monkeypatch):
    path = tmp_path / "judging.csv"
    monkeypatch.setattr(evaluate, "JUDGING_FILE", path)
    queries = [{"id": 1, "question": "q", "expected": "e"}]
    answer = lambda text: {1: {"status": bot.ANSWERED, "answer": text}}
    args = (queries, {1: [(chunk("a", "1", "t"), 0.9)]})
    assert evaluate.update_judging(*args, answer("line one\nline two"))[1]["correct"] == ""
    rows = path.read_text(encoding="utf-8-sig").replace('line two",,,', 'line two",y,n,Sam')
    path.write_text(rows, encoding="utf-8-sig")
    kept = evaluate.update_judging(*args, answer("line one\nline two"))[1]
    assert (kept["correct"], kept["grounded"], kept["judge"]) == ("y", "n", "Sam")
    assert evaluate.update_judging(*args, answer("different"))[1]["correct"] == ""


def test_answers_resume_and_stop_on_error(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "ANSWERS_FILE", tmp_path / "answers.json")
    monkeypatch.setattr(evaluate, "SECONDS_BETWEEN_CALLS", 0)
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    queries = [{"id": i, "question": f"q{i}"} for i in (1, 2, 3)]
    sources = [(chunk("a", "1", "t"), 0.9)]
    retrieved = {i: sources for i in (1, 2, 3)}

    class Bot:
        asked = []
        fail = {"q2"}
        def ask(self, q):
            self.asked.append(q)
            return bot.Reply(bot.ERROR, "", error="limit") if q in self.fail else bot.Reply(bot.ANSWERED, q, sources, "m")

    b = Bot()
    assert set(evaluate.collect_answers(queries, retrieved, b)) == {1}
    assert b.asked == ["q1", "q2"]          # stopped at the failure
    b.fail = set()
    assert set(evaluate.collect_answers(queries, retrieved, b)) == {1, 2, 3}
    assert b.asked == ["q1", "q2", "q2", "q3"]      # q1 was not asked again
