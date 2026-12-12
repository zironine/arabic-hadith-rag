"""
Baselines for the comparison (the project asks for at least two).

  1. no_retrieval : the same LLM answers from memory, with NO retrieved hadiths. It shows what retrieval adds:
                    how often a model cites the right hadith unaided, how it cites hadiths outside the indexed corpus
                    (which this project cannot verify), and whether it declines out-of-corpus questions.
  2. bm25         : classic keyword search (BM25) over the same 1,000 indexed documents, no embeddings, no LLM.
                    It is the retrieval baseline for BGE-M3 dense retrieval (compare "retrieval hit@5").

    python -m eval.baselines --baseline bm25
    python -m eval.baselines --baseline no_retrieval --provider ollama --model llama3
    python -m eval.baselines --baseline no_retrieval --provider gemini --model gemini-2.5-flash-lite
Results: eval/results/baseline_*.json and .csv (then run: python -m eval.compare).
"""
import argparse
import csv
import json
import math
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import config
from eval import EVAL_DIR
from eval.run_eval import _by, gold_keys, load
from src import llm
from src.errors import HadithRAGError
from src.prompts import NOT_FOUND_EN
from src.rag import _CITE_RE
from src.records import parse_document
from src.text_utils import normalize_arabic

SYSTEM_NO_RETRIEVAL = f"""You are a respectful assistant that answers questions about the Hadith of Sahih al-Bukhari and Sahih Muslim.
Cite the exact collection and Hadith number for every Hadith you mention, in the form [bukhari:NUMBER] or [muslim:NUMBER].
Do not interpret and do not give fatwas. If you do not know the answer, reply exactly: {NOT_FOUND_EN}"""
USER_NO_RETRIEVAL = "Question: {question}\n\nAnswer (with Hadith numbers):"


# ------------------------------------------------------------------------------------------------ BM25
def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", normalize_arabic(text).lower()) if len(t) > 1]


class BM25Index:
    """Okapi BM25 over the indexed documents (Arabic + English text, as embedded)."""

    def __init__(self, refs: list[str], documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.refs, self.k1, self.b = refs, k1, b
        self.tf = [Counter(tokenize(d)) for d in documents]
        self.len = [sum(c.values()) for c in self.tf]
        self.avgdl = sum(self.len) / len(self.len)
        df = Counter(t for c in self.tf for t in c)
        n = len(documents)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def load(cls) -> "BM25Index":
        rec = json.loads(config.EMB_RECORDS.read_text(encoding="utf-8"))
        return cls([m["reference_id"] for m in rec["metadatas"]], rec["documents"])

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        terms = [t for t in tokenize(query) if t in self.idf]
        scores = []
        for i, c in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avgdl)
            scores.append(sum(self.idf[t] * c[t] * (self.k1 + 1) / (c[t] + norm) for t in terms if t in c))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.refs[i], scores[i]) for i in order]


# ------------------------------------------------------------------------------------- citation parsing
def parse_citations(text: str) -> set[tuple[str, str]]:
    """{(collection, number digits)} for every reference in free text. Letter suffixes (muslim:700d) are ignored,
    which is generous to a model that cites 'Muslim 700'."""
    return {(m.group(1).lower(), re.match(r"\d+", m.group(2)).group()) for m in _CITE_RE.finditer(text)}


def _nums(refs) -> set[tuple[str, str]]:
    return {(r.partition(":")[0].lower(), re.match(r"\d+", r.partition(":")[2]).group()) for r in refs}


# ------------------------------------------------------------------------------------------- runners
def run_bm25(questions: list[dict], k: int) -> tuple[dict, list[dict]]:
    index, rows = BM25Index.load(), []
    for q in questions:
        top = index.search(q["question"], k)
        refs = [r.lower() for r, _ in top]
        g = gold_keys(q)
        rows.append({
            "id": q["id"], "type": q["type"], "topic": q.get("topic", ""), "lang": q.get("lang", ""), "question": q["question"],
            "top_refs": ";".join(refs), "top_score": round(top[0][1], 3) if top else 0.0, "gold": ";".join(sorted(g)),
            "hit_at_k": bool(g & set(refs)) if g else "", "hit_at_1": (refs[0] in g) if (g and refs) else "",
            "correct": bool(g & set(refs)) if g else "",
        })
    inc = [r for r in rows if r["type"] == "in_corpus"]
    summary = {
        "kind": "baseline", "baseline": "bm25", "provider": "-", "model": "BM25 keyword search", "k": k,
        "n_in": len(inc), "n_out": len(rows) - len(inc),
        "hadith_accuracy": None, "refusal_rate": None, "false_refusal_rate": None,
        "retrieval_hit_at_k": round(sum(bool(r["hit_at_k"]) for r in inc) / max(len(inc), 1), 3),
        "retrieval_hit_at_1": round(sum(bool(r["hit_at_1"]) for r in inc) / max(len(inc), 1), 3),
        "accuracy_by_topic": _by(inc, "topic"), "accuracy_by_language": _by(inc, "lang"),
    }
    return summary, rows


def run_no_retrieval(questions: list[dict], provider: str, model: str | None) -> tuple[dict, list[dict]]:
    indexed = _nums(m["reference_id"] for m in json.loads(config.EMB_RECORDS.read_text(encoding="utf-8"))["metadatas"])
    rows, all_cites = [], 0
    for q in questions:
        text = llm.generate(SYSTEM_NO_RETRIEVAL, USER_NO_RETRIEVAL.format(question=q["question"]), provider, model,
                            allow_fallback=False).text
        cites = parse_citations(text)
        refused = NOT_FOUND_EN.lower().rstrip(".") in text.lower() and not cites
        g, is_in = _nums(gold_keys(q)), q["type"] == "in_corpus"
        all_cites += len(cites)
        rows.append({
            "id": q["id"], "type": q["type"], "topic": q.get("topic", ""), "lang": q.get("lang", ""), "question": q["question"],
            "refused": refused, "cited": ";".join(sorted(f"{c}:{n}" for c, n in cites)),
            "outside_index": ";".join(sorted(f"{c}:{n}" for c, n in cites - indexed)),
            "gold": ";".join(sorted(f"{c}:{n}" for c, n in g)),
            "correct": (bool(g & cites) and not refused) if is_in else refused,
            "answer": text.replace("\n", " "), "human_1_5": "",
        })
    inc = [r for r in rows if r["type"] == "in_corpus"]
    out = [r for r in rows if r["type"] == "out_of_corpus"]
    outside = sum(len([x for x in r["outside_index"].split(";") if x]) for r in rows)
    summary = {
        "kind": "baseline", "baseline": "no_retrieval", "provider": provider, "model": model or "(default)",
        "n_in": len(inc), "n_out": len(out),
        "hadith_accuracy": round(sum(r["correct"] for r in inc) / max(len(inc), 1), 3),
        "refusal_rate": round(sum(r["refused"] for r in out) / max(len(out), 1), 3),
        "false_refusal_rate": round(sum(r["refused"] for r in inc) / max(len(inc), 1), 3),
        "retrieval_hit_at_k": None,
        "citations_outside_indexed_corpus": f"{outside}/{all_cites}",
        "accuracy_by_topic": _by(inc, "topic"), "accuracy_by_language": _by(inc, "lang"),
    }
    return summary, rows


def _save(tag: str, summary: dict, rows: list[dict]) -> None:
    results = EVAL_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / f"{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(results / f"{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Per-question details: eval/results/{tag}.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, choices=["bm25", "no_retrieval"])
    ap.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    ap.add_argument("--provider", default=config.LLM_PRIMARY, choices=config.PROVIDERS)
    ap.add_argument("--model", default=None)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--mvp", action="store_true", help="only the 30-question core set")
    a = ap.parse_args()
    questions = load(Path(a.questions))
    if a.mvp:
        questions = [q for q in questions if q.get("mvp")]
    t0 = time.time()
    if a.baseline == "bm25":
        summary, rows = run_bm25(questions, a.k)
        tag = "baseline_bm25"
    else:
        try:
            summary, rows = run_no_retrieval(questions, a.provider, a.model)
        except llm.LLMUnavailableError as err:
            print("Cannot run the baseline: " + "; ".join(x.message for x in err.attempts), file=sys.stderr)
            return 2
        except HadithRAGError as err:
            print(err.user_message, file=sys.stderr)
            return 2
        tag = f"baseline_no_retrieval_{a.provider}_{(a.model or 'default').replace(':', '-')}"
    summary["seconds"] = round(time.time() - t0, 1)
    summary["set"] = "mvp (30 questions)" if a.mvp else "full"
    _save(tag, summary, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
