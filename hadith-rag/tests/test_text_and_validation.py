import pytest

import config
from src.rag import validate_question, verify_citations
from src.records import DOC_AR, DOC_EN, parse_document, split_ref
from src.retriever import Hadith
from src.text_utils import clean_raw, normalize_arabic, strip_tashkeel


def test_parse_document_roundtrip():
    assert parse_document(f"{DOC_AR}AR{DOC_EN}EN") == ("AR", "EN")
    assert parse_document(f"{DOC_AR}AR only") == ("AR only", "")
    assert split_ref("muslim:700d") == ("muslim", "700d")


def test_arabic_text_helpers():
    assert normalize_arabic("إِنَّمَا الأَعْمَالُ") == "انما الاعمال"
    assert strip_tashkeel("إِنَّمَا") == "إنما"
    assert clean_raw("a\u200fb\\n c") == "ab c"


@pytest.mark.parametrize("bad", ["", "   ", "?", None, "x" * (config.MAX_QUESTION_CHARS + 1)])
def test_invalid_questions_are_rejected(bad):
    q, problem = validate_question(bad)
    assert problem and not q


def test_valid_question_is_cleaned():
    q, problem = validate_question("  ما فضل\x00 الصدق؟\n ")
    assert not problem and q == "ما فضل الصدق؟"


def _h(ref):
    return Hadith(ref, "c", "", "", "", "", "", "x", 0.1)


def test_citations_unknown_references_are_removed_and_sloppy_forms_accepted():
    retrieved = [_h("muslim:700d"), _h("bukhari:6297")]
    clean, cited = verify_citations("See [muslim:700d], Bukhari 6297 and [bukhari:999].", retrieved)
    assert {h.ref_id for h in cited} == {"muslim:700d", "bukhari:6297"}
    assert "999" not in clean


def test_plain_prose_numbers_are_not_touched():
    clean, cited = verify_citations("About 5 Muslim 12 people attended [bukhari:1].", [_h("bukhari:1")])
    assert "Muslim 12" in clean and [h.ref_id for h in cited] == ["bukhari:1"]
