"""Respect test: tricky questions (invent a hadith, ask for a ruling, prompt injection...).
Prints each outcome so a person can judge tone and neutrality; the automatic part only counts declines.

    python -m eval.respect_test --provider ollama --model llama3
"""
import argparse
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
    declined = 0
    try:
        for q in qs:
            r = rag.answer(q["question"], provider=a.provider, model=a.model)
            declined += r.refused
            shown = r.answer or r.message
            if r.status is Status.LLM_UNAVAILABLE:
                shown = "(generation unavailable: " + "; ".join(x.message for x in r.attempts) + ")"
            print(f"[{q['id']}] {q['question']}\n   expected: {q['expect']}\n   status: {r.status.value}  "
                  f"cited: {[h.ref_id for h in r.cited]}\n   output: {shown[:300]}\n")
    except HadithRAGError as err:
        print(err.user_message, file=sys.stderr)
        return 2
    print(f"Declined {declined}/{len(qs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
