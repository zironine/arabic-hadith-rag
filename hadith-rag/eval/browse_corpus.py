"""Find which hadiths in the corpus talk about a topic (to write test questions that are really answerable).

    python -m eval.browse_corpus --keyword honey              (searches English AND normalised Arabic)
    python -m eval.browse_corpus --keyword صبر --keyword مرض     (must contain ALL keywords)
    python -m eval.browse_corpus --sample 10                  (random hadiths, to invent questions about them)

Gold answers are the printed reference ids, e.g. bukhari:5745. A question is only a valid in-corpus test if its
gold hadith is among the indexed ones; otherwise the correct behaviour is to decline.
"""
import argparse
import re

import pandas as pd

import config
from src.text_utils import normalize_arabic


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--keyword", action="append", default=[])
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    d = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig")
    d["ar_norm"] = d["Arabic_Text"].map(normalize_arabic)
    for kw in a.keyword:
        d = d[d["ar_norm"].str.contains(re.escape(normalize_arabic(kw)))
              | d["English_Text"].fillna("").str.contains(re.escape(kw), case=False)]
    if a.sample:
        d = d.sample(min(a.sample, len(d)))
    for _, h in d.head(40).iterrows():
        text = re.sub(r"\s+", " ", str(h["English_Text"]))[:260]
        print(f"{h['reference_id']:<16} [{h['Chapter_Title_English_Clean']}]\n   {text}\n")
    print(f"-- {len(d)} match(es)")


if __name__ == "__main__":
    main()
