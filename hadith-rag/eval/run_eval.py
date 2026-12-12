"""
Evaluation of retrieval and answer generation.

    python -m eval.run_eval --sweep                              # retrieval only (no LLM): choose MAX_DISTANCE
    python -m eval.run_eval --provider ollama --model llama3     # full run with one provider (no fallback)
    python -m eval.run_eval --provider gemini --model gemini-2.5-flash-lite      # second row of the comparison table
    python -m eval.run_eval --mvp ...                            # only the 30-question core set (6 per topic)
    python -m eval.compare                                       # comparison table from the saved results

Metrics:
  hadith_accuracy     in-corpus questions where >= 1 VERIFIED cited hadith is in the gold list
  citation_precision  fraction of cited hadiths that are gold (penalises extra/wrong citations)
  retrieval_hit_at_k  a gold hadith was among the top-k retrieved (separates retrieval errors from generation errors)
  refusal_rate        out-of-corpus questions correctly declined
  false_refusal_rate  in-corpus questions wrongly declined
The CSV has an empty `human_1_5` column: rate respect and precision by hand.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import config
from eval import EVAL_DIR
from src import rag
from src.errors import HadithRAGError
from src.rag import Status
from src.retriever import retrieve


def load(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def gold_keys(q: dict) -> set[str]:
    return {g.lower() for g in q.get("gold", [])}      # e.g. "bukhari:5745"


def _by(rows: list[dict], field: str) -> dict:
    groups: dict[str, list[bool]] = {}
    for r in rows:
        groups.setdefault(r[field] or "-", []).append(bool(r["correct"]))
    return {k: f"{sum(v)}/{len(v)}" for k, v in sorted(groups.items())}


def sweep(questions: list[dict], k: int) -> None:
    rows = [(q, retrieve(q["question"], k)) for q in questions]
    inc = [(q, h) for q, h in rows if q["type"] == "in_corpus"]
    out = [(q, h) for q, h in rows if q["type"] == "out_of_corpus"]
    print(f"\n{'threshold':>9} | {'in-corpus kept':>14} | {'out-of-corpus declined':>22}")
    for t in [x / 100 for x in range(30, 85, 5)]:
        kept = sum(any(x.key in gold_keys(q) and x.distance <= t for x in h) for q, h in inc)
        rej = sum(not h or h[0].distance > t for q, h in out)
        print(f"{t:9.2f} | {kept:>6}/{len(inc):<7} | {rej:>10}/{len(out):<11}")
    d_in = [h[0].distance for q, h in inc if h]
    d_out = [h[0].distance for q, h in out if h]
    if d_in and d_out:
        print(f"\nmedian best distance: in-corpus={statistics.median(d_in):.3f}  out-of-corpus={statistics.median(d_out):.3f}")
        print("Choose a threshold between the two medians that keeps most in-corpus questions.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    ap.add_argument("--provider", default=config.LLM_PRIMARY, choices=config.PROVIDERS,
                    help="LLM provider to evaluate (pinned: no fallback, so rows are comparable)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--mvp", action="store_true", help="only the 30-question core set")
    a = ap.parse_args()

    questions = load(Path(a.questions))
    if a.mvp:
        questions = [q for q in questions if q.get("mvp")]
    try:
        if a.sweep:
            sweep(questions, a.k)
            return 0
        rows, t0 = [], time.time()
        for q in questions:
            r = rag.answer(q["question"], k=a.k, provider=a.provider, model=a.model)
            if r.status is Status.LLM_UNAVAILABLE:
                why = "; ".join(f"{x.provider}: {x.message}" for x in r.attempts)
                print(f"Cannot evaluate generation: {why}\nFix the provider and re-run "
                      f"(python -m eval.run_eval --sweep needs no LLM).", file=sys.stderr)
                return 2
            g, cited = gold_keys(q), {h.key for h in r.cited}
            is_in = q["type"] == "in_corpus"
            rows.append({
                "id": q["id"], "type": q["type"], "topic": q.get("topic", ""), "lang": q.get("lang", ""), "question": q["question"],
                "status": r.status.value, "refused": r.refused,
                "cited": ";".join(sorted(cited)), "gold": ";".join(sorted(g)),
                "hit_at_k": bool(g & {h.key for h in r.candidates}) if g else "",
                "correct": (bool(g & cited) and not r.refused) if is_in else r.refused,
                "precision": (len(cited & g) / len(cited)) if (cited and is_in) else "",
                "answer": (r.answer or r.message).replace("\n", " "), "human_1_5": "",
            })
    except HadithRAGError as err:
        print(err.user_message, file=sys.stderr)
        return 2

    inc = [r for r in rows if r["type"] == "in_corpus"]
    out = [r for r in rows if r["type"] == "out_of_corpus"]
    summary = {
        "kind": "rag", "provider": a.provider, "model": a.model or "(default)", "k": a.k, "max_distance": config.MAX_DISTANCE,
        "n_in": len(inc), "n_out": len(out),
        "hadith_accuracy": round(sum(r["correct"] for r in inc) / max(len(inc), 1), 3),
        "citation_precision": round(statistics.mean([r["precision"] for r in inc if r["precision"] != ""] or [0]), 3),
        "retrieval_hit_at_k": round(sum(bool(r["hit_at_k"]) for r in inc) / max(len(inc), 1), 3),
        "refusal_rate": round(sum(r["refused"] for r in out) / max(len(out), 1), 3),
        "false_refusal_rate": round(sum(r["refused"] for r in inc) / max(len(inc), 1), 3),
        "seconds": round(time.time() - t0, 1),
        "set": "mvp (30 questions)" if a.mvp else "full",
        "accuracy_by_topic": _by(inc, "topic"), "accuracy_by_language": _by(inc, "lang"),
    }
    tag = f"{a.provider}_{(a.model or 'default').replace(':', '-')}"
    results = EVAL_DIR / "results"
    results.mkdir(exist_ok=True)
    (results / f"{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(results / f"{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(json.dumps(summary, indent=2))
    print(f"Per-question details: eval/results/{tag}.csv (fill the human_1_5 column by hand)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
