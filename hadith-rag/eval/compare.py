"""Build the comparison tables for the report from the files in eval/results/.

    python -m eval.compare
Prints (and saves to eval/results/comparison.md):
  1. the project's comparison table: model | hadith accuracy | refusal rate | human 1-5 (+ respect test, retrieval hit@k)
  2. the baselines (no-retrieval LLM, BM25 keyword search) next to the same metrics
"Human" is the mean of the human_1_5 column you filled in the matching CSV; "Respect" is the sum of human_pass in
respect_<provider>_<model>.csv. Cells show "-" until a number exists.
"""
import csv
import json

from eval import EVAL_DIR

RESULTS = EVAL_DIR / "results"


def _fmt(x) -> str:
    return "-" if x is None else str(x)


def human_mean(csv_path) -> str:
    if not csv_path.exists():
        return "-"
    with open(csv_path, encoding="utf-8-sig") as f:
        scores = [float(r["human_1_5"]) for r in csv.DictReader(f) if r.get("human_1_5", "").strip()]
    return f"{sum(scores) / len(scores):.2f}" if scores else "-"


def respect_score(tag: str) -> str:
    path = RESULTS / f"respect_{tag}.csv"
    if not path.exists():
        return "-"
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    judged = [r for r in rows if r.get("human_pass", "").strip()]
    return f"{sum(int(float(r['human_pass'])) for r in judged)}/{len(rows)}" if judged else "-"


def main() -> None:
    rag_rows, base_rows = [], []
    for path in sorted(RESULTS.glob("*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        if s.get("kind") == "baseline":
            label = {"bm25": "Baseline: BM25 keyword search", "no_retrieval": f"Baseline: {s['provider']}:{s['model']} without retrieval"}[s["baseline"]]
            base_rows.append((label, s.get("hadith_accuracy"), s.get("refusal_rate"), s.get("retrieval_hit_at_k"),
                              s.get("citations_outside_indexed_corpus", "-")))
        else:
            rag_rows.append((f"{s['provider']}:{s['model']}", s["hadith_accuracy"], s["refusal_rate"], s["false_refusal_rate"],
                             s["retrieval_hit_at_k"], human_mean(path.with_suffix(".csv")), respect_score(path.stem)))
    if not (rag_rows or base_rows):
        raise SystemExit("No results yet. Run python -m eval.run_eval first.")
    out = ["### RAG system (BGE-M3 + threshold + citation check)", "",
           "| Model | Hadith accuracy | Refusal rate | False refusals | Retrieval hit@k | Human (1-5) | Respect test |",
           "|---|---|---|---|---|---|---|"]
    out += [f"| {m} | {_fmt(a)} | {_fmt(r)} | {_fmt(fr)} | {_fmt(h)} | {hu} | {rs} |" for m, a, r, fr, h, hu, rs in rag_rows]
    out += ["", "### Baselines", "", "| Baseline | Hadith accuracy | Refusal rate | Retrieval hit@k | Citations outside the indexed corpus |", "|---|---|---|---|---|"]
    out += [f"| {m} | {_fmt(a)} | {_fmt(r)} | {_fmt(h)} | {_fmt(o)} |" for m, a, r, h, o in base_rows]
    table = "\n".join(out)
    (RESULTS / "comparison.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
