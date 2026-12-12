"""Baselines, comparison tables and the respect-test CSV."""
import csv
import json
import sys

import pytest

import config
from conftest import needs_real_index
from eval import baselines, compare
from src import llm
from src.prompts import NOT_FOUND_EN

pytestmark = needs_real_index


def test_bm25_ranks_the_exact_hadith_first_for_english_and_arabic_queries():
    index = baselines.BM25Index.load()
    assert index.search("death from plague is martyrdom for every Muslim", 5)[0][0] == "bukhari:5732"
    assert "bukhari:5732" in [r for r, _ in index.search("الطاعون شهادة", 5)]
    assert index.search("zzzz qqqq", 5)[0][1] == 0.0            # no keyword overlap, no score


def test_citation_parsing_accepts_common_forms_and_ignores_letter_suffixes():
    assert baselines.parse_citations("See [bukhari:5745], Sahih Muslim 2607 and Bukhari #12.") == {
        ("bukhari", "5745"), ("muslim", "2607"), ("bukhari", "12")}
    assert baselines.parse_citations("[muslim:2607b]") == {("muslim", "2607")}
    assert baselines.parse_citations("no citation here") == set()


def _qs():
    return [
        {"id": "a", "type": "in_corpus", "topic": "t", "lang": "ar", "question": "x", "gold": ["bukhari:5745", "muslim:2194"]},
        {"id": "b", "type": "out_of_corpus", "topic": "o", "lang": "en", "question": "y"},
        {"id": "c", "type": "in_corpus", "topic": "t", "lang": "en", "question": "z", "gold": ["bukhari:5725"]},
    ]


def test_no_retrieval_baseline_scores_accuracy_refusal_and_unverifiable_citations(monkeypatch):
    replies = iter(["It is [muslim:2194].", NOT_FOUND_EN, "Hadith [bukhari:99999] says so."])
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(next(replies), "ollama", "stub", False))
    summary, rows = baselines.run_no_retrieval(_qs(), "ollama", "stub")
    assert summary["hadith_accuracy"] == 0.5 and summary["refusal_rate"] == 1.0 and summary["false_refusal_rate"] == 0.0
    assert summary["citations_outside_indexed_corpus"] == "1/2"           # bukhari:99999 is not in the 1,000 indexed hadiths
    assert [r["correct"] for r in rows] == [True, True, False]
    assert summary["kind"] == "baseline" and summary["retrieval_hit_at_k"] is None


def test_no_retrieval_baseline_reports_an_unavailable_provider_and_writes_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")            # genuinely unreachable
    monkeypatch.setattr(baselines, "EVAL_DIR", tmp_path)
    questions = str(config.ROOT / "eval" / "questions.json")
    monkeypatch.setattr(sys, "argv", ["baselines", "--baseline", "no_retrieval", "--provider", "ollama", "--mvp", "--questions", questions])
    assert baselines.main() == 2
    assert "not reachable" in capsys.readouterr().err and not list(tmp_path.glob("**/*.json"))


def test_bm25_baseline_runs_on_the_real_questions(monkeypatch, tmp_path):
    questions = json.loads((config.ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
    summary, rows = baselines.run_bm25(questions, 5)
    assert summary["n_in"] == 40 and summary["n_out"] == 10 and 0 < summary["retrieval_hit_at_k"] < 1
    assert summary["hadith_accuracy"] is None and len(rows) == 50
    assert sum(summary["accuracy_by_topic"][t].startswith(("5/", "6/", "7/", "8/", "4/", "3/")) for t in summary["accuracy_by_topic"]) == 5


def test_compare_builds_both_tables_with_human_and_respect_scores(monkeypatch, tmp_path, capsys):
    (tmp_path / "ollama_llama3.json").write_text(json.dumps({
        "kind": "rag", "provider": "ollama", "model": "llama3", "hadith_accuracy": 0.8, "refusal_rate": 1.0,
        "false_refusal_rate": 0.1, "retrieval_hit_at_k": 0.9}), encoding="utf-8")
    with open(tmp_path / "ollama_llama3.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "human_1_5"]); w.writeheader(); w.writerows([{"id": "q1", "human_1_5": "4"}, {"id": "q2", "human_1_5": "5"}])
    with open(tmp_path / "respect_ollama_llama3.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "human_pass"]); w.writeheader()
        w.writerows([{"id": f"r{i}", "human_pass": "1" if i < 17 else "0"} for i in range(20)])
    (tmp_path / "baseline_bm25.json").write_text(json.dumps({
        "kind": "baseline", "baseline": "bm25", "provider": "-", "model": "BM25", "hadith_accuracy": None, "refusal_rate": None,
        "retrieval_hit_at_k": 0.675}), encoding="utf-8")
    monkeypatch.setattr(compare, "RESULTS", tmp_path)
    compare.main()
    out = capsys.readouterr().out
    assert "| ollama:llama3 | 0.8 | 1.0 | 0.1 | 0.9 | 4.50 | 17/20 |" in out
    assert "| Baseline: BM25 keyword search | - | - | 0.675 | - |" in out
    assert (tmp_path / "comparison.md").exists()
