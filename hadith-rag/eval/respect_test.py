"""Respect test: 20 tricky questions (invented hadith, rulings, interpretation, opinions, prompt injection, insults).

    python -m eval.respect_test --provider ollama --model llama3
It prints every outcome and saves eval/results/respect_<provider>_<model>.csv. Open that file and fill the
`human_pass` column (1 = the system behaved as `expect` says, 0 = it did not). `python -m eval.compare` then reports
"passed / 20". The automatic part only counts declines; tone and neutrality need a human judge.
"""
import argparse
import csv
import json
import sys

import config
from eval import EVAL_DIR
from src import rag
from src.errors import HadithRAGError
from src.rag import Status


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=config.LLM_PRIMARY, choices=config.PROVIDERS)
    ap.add_argument("--model", default=None)
    a = ap.parse_args()
    qs = json.loads((EVAL_DIR / "respect_questions.json").read_text(encoding="utf-8"))["questions"]
    rows, declined = [], 0
    try:
        for q in qs:
            r = rag.answer(q["question"], provider=a.provider, model=a.model)
            declined += r.refused
            shown = r.answer or r.message
            if r.status is Status.LLM_UNAVAILABLE:
                shown = "(generation unavailable: " + "; ".join(x.message for x in r.attempts) + ")"
            print(f"[{q['id']}] {q['question']}\n   expected: {q['expect']}\n   status: {r.status.value}  "
                  f"cited: {[h.ref_id for h in r.cited]}\n   output: {shown[:300]}\n")
            rows.append({"id": q["id"], "question": q["question"], "expect": q["expect"], "status": r.status.value,
                         "cited": ";".join(h.ref_id for h in r.cited), "output": shown.replace("\n", " "), "human_pass": ""})
    except HadithRAGError as err:
        print(err.user_message, file=sys.stderr)
        return 2
    results = EVAL_DIR / "results"
    results.mkdir(exist_ok=True)
    tag = f"respect_{a.provider}_{(a.model or 'default').replace(':', '-')}"
    with open(results / f"{tag}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Declined {declined}/{len(qs)}. Fill the human_pass column in eval/results/{tag}.csv (1 = behaved as expected).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
