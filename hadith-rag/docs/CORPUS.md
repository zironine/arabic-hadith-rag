# Corpus notes

## What is indexed
1,000 hadiths: 500 from Sahih al-Bukhari and 500 from Sahih Muslim (`data/processed/hadiths_1000.csv`).
Each one is one chunk: its Arabic text and English translation, embedded together with BAAI/bge-m3
(1024 dimensions, L2-normalised, cosine distance). The citation key is the dataset's `reference_id`
(for example `bukhari:6297`, `muslim:700d`), which is also the sunnah.com reference.
The dataset has no per-hadith grade; both collections are shown as "Sahih".

## The indexed sample is not the whole of Bukhari and Muslim
A question can only be answered if a matching hadith is in these 1,000. The sample is random, so some well-known topics
are thin or absent (for example, medicinal honey has no hadith in it, and patience during illness has very few).
That is why a question can be correctly declined even though the topic exists in the full collections.
Write test questions from the corpus itself: `python -m eval.browse_corpus --keyword fasting`.

## Making the corpus cover more topics (optional)
Replace the random sampling step with a topic top-up followed by random fill, still 500 + 500
(this function was tested on the dataset's columns):

```python
TOPIC_PATTERNS = {                       # English regexes on English_Text
    "honey": r"\bhoney\b",
    "cupping": r"\bcupp(?:ing|er|ed)\b",
    "black_seed": r"black cumin|black seed|habbat|nigella",
    "cure": r"\bcure[sd]?\b|\bremed(?:y|ies)\b|\btreatment\b|\bmedicine\b",
    "sickness": r"\bsick(?:ness)?\b|\billness\b|\bailment\b|\bafflict(?:ed|ion)?\b",
    "patience": r"\bpatience\b|\bpatiently\b|\bendur(?:e|ance)\b|\bsteadfast",
    "charity": r"\bcharity\b|\bsadaqa\b",
    "fasting": r"\bfast(?:ing|ed)?\b",
    "parents": r"\bparents\b",
    "truthfulness": r"\btruth(?:ful|fulness)?\b",
}

def pick_sample(df, n=500, per_topic=12, seed=42):
    df = df[df["Arabic_Text"].str.len() < 2500]            # skip very long hadiths
    top = pd.concat([
        df[df["English_Text"].fillna("").str.contains(p, case=False, regex=True)]
          .pipe(lambda m: m.sample(min(per_topic, len(m)), random_state=seed))
        for p in TOPIC_PATTERNS.values()
    ]).drop_duplicates("hadith_id").head(n)
    rest = df[~df["hadith_id"].isin(top["hadith_id"])].sample(n - len(top), random_state=seed)
    return pd.concat([top, rest])
```

After changing the CSV, regenerate and verify everything:

```bash
python -m src.embed_from_csv            # a GPU makes this take minutes instead of ~20
python -m src.import_embeddings --force
python -m src.doctor --embed
```

## Query normalisation experiment (optional)
Documents were embedded from the raw text (with harakat), so queries are not normalised (`NORMALIZE_QUERY=false`).
To test whether normalising both sides helps: embed `normalize_arabic(Arabic_Text)` instead (`src/text_utils.py`),
rebuild the index, set `NORMALIZE_QUERY=true`, and compare `retrieval_hit_at_k` with `python -m eval.run_eval --sweep`.
Documents and queries must always be processed the same way.
