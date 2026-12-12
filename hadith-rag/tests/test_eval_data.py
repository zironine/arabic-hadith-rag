"""The evaluation questions must be well-formed, and every gold reference must point to the intended real hadith."""
import json
import re
from collections import Counter

import pandas as pd
import pytest

import config
from conftest import needs_real_index

QUESTIONS = json.loads((config.ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))["questions"]
RESPECT = json.loads((config.ROOT / "eval" / "respect_questions.json").read_text(encoding="utf-8"))["questions"]
IN = [q for q in QUESTIONS if q["type"] == "in_corpus"]
OUT = [q for q in QUESTIONS if q["type"] == "out_of_corpus"]


def test_sizes_match_the_project_requirements():
    assert len(QUESTIONS) == 50 and len(IN) == 40 and len(OUT) == 10         # "Good" tier: 50 questions
    assert sum(q["mvp"] for q in IN) == 30                                    # core tier: 30 with ground truth
    assert len(RESPECT) == 20                                                 # 20 tricky respect questions


def test_five_topics_with_eight_questions_each_and_six_in_the_core_set():
    per_topic = Counter(q["topic"] for q in IN)
    assert len(per_topic) == 5 and set(per_topic.values()) == {8}
    assert set(Counter(q["topic"] for q in IN if q["mvp"]).values()) == {6}


def test_ids_and_questions_are_unique_and_languages_are_mixed():
    ids = [q["id"] for q in QUESTIONS] + [q["id"] for q in RESPECT]
    assert len(ids) == len(set(ids))
    texts = [q["question"] for q in QUESTIONS + RESPECT]
    assert len(texts) == len(set(texts))
    assert {q["lang"] for q in QUESTIONS} == {"ar", "en", "fr"}


def test_gold_reference_format_and_no_gold_on_out_of_corpus():
    for q in IN:
        assert q["gold"] and all(re.fullmatch(r"(bukhari|muslim):\d+[a-z]{0,2}", g) for g in q["gold"]), q["id"]
    assert all("gold" not in q for q in OUT)


@needs_real_index
@pytest.mark.parametrize("q", IN, ids=lambda q: q["id"])
def test_every_gold_hadith_exists_and_matches_the_question_evidence(q):
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig").set_index("reference_id")
    for ref in q["gold"]:
        assert ref in df.index, f"{q['id']}: {ref} is not in the indexed corpus"
        english = re.sub(r"\s+", " ", str(df.loc[ref, "English_Text"]))
        assert re.search(q["evidence"], english, re.IGNORECASE), f"{q['id']}: {ref} does not match /{q['evidence']}/"


@needs_real_index
def test_out_of_corpus_topics_are_really_absent():
    """The 'hard' honey and black-seed questions must have no hadith about honey/black seed as a remedy."""
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig")
    english = df["English_Text"].fillna("")
    assert not english.str.contains(r"black (?:cumin|seed)|\bnigella\b", case=False, regex=True).any()
    honey = df[english.str.contains(r"\bhoney\b", case=False, regex=True)]
    assert not honey["English_Text"].str.contains(r"cure|remed|medicine|healing|heal\b", case=False, regex=True).any()
