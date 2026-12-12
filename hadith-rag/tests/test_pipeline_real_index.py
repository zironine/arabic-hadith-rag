"""The whole RAG pipeline on the real dataset and index."""
import pytest

import config
from conftest import needs_real_index
from src import llm, rag
from src.errors import IndexIncompatibleError
from src.prompts import NOT_FOUND_EN
from src.rag import Status
from src.retriever import retrieve

pytestmark = needs_real_index
SAMPLE = [0, 137, 404, 500, 777, 999]   # both collections, short and long hadiths


@pytest.mark.parametrize("i", SAMPLE)
def test_a_hadith_is_its_own_nearest_neighbour_and_fields_are_parsed(use_vector, artifacts, i):
    ref = use_vector(i)
    top = retrieve("anything", 5)
    assert top[0].ref_id == ref and top[0].distance < 1e-4
    assert [h.distance for h in top] == sorted(h.distance for h in top)
    h = top[0]
    assert h.arabic and h.collection in ("Sahih al-Bukhari", "Sahih Muslim")
    assert h.url.startswith(config.SUNNAH_URL_PREFIX) and h.ref_id in h.url
    # the text we return is byte-for-byte the indexed text
    assert artifacts[1]["documents"][i].count(h.arabic[:30]) >= 1


def test_answered_uses_verified_citations_and_dataset_text(use_vector, monkeypatch):
    ref = use_vector(137)
    top = retrieve("q", 5)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(
        f"The relevant text is [{ref}]. See also [bukhari:99999].", "ollama", "llama3", False,
        [llm.Attempt("ollama", "llama3", True)]))
    r = rag.answer("ما فضل الصدق؟", max_distance=1.0)
    assert r.status is Status.ANSWERED and not r.refused
    assert [h.ref_id for h in r.cited] == [ref]
    assert "99999" not in r.answer                      # invented reference removed
    assert r.cited[0].arabic == top[0].arabic           # displayed text = dataset text
    assert r.provider == "ollama" and not r.fallback_used


def test_nothing_close_enough_declines_without_calling_the_llm(use_vector, monkeypatch):
    use_vector(10)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: pytest.fail("LLM must not be called"))
    r = rag.answer("ما فضل الصدق؟", max_distance=-1.0)
    assert r.status is Status.NO_RELEVANT_HADITH and r.refused and r.answer is None and r.candidates


def test_llm_says_not_found(use_vector, monkeypatch):
    use_vector(10)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(NOT_FOUND_EN, "ollama", "m", False))
    r = rag.answer("ما فضل الصدق؟", max_distance=1.0)
    assert r.status is Status.INSUFFICIENT_EVIDENCE and r.answer is None and r.relevant


def test_answer_without_a_verifiable_citation_is_withheld(use_vector, monkeypatch):
    use_vector(10)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation("Honesty is good.", "ollama", "m", False))
    r = rag.answer("ما فضل الصدق؟", max_distance=1.0)
    assert r.status is Status.UNVERIFIED_ANSWER and r.answer is None and r.refused


def test_llm_unavailable_still_returns_real_sources_and_never_an_answer(use_vector, monkeypatch):
    """Genuine failure: nothing listens on the Ollama port and there is no Gemini key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")
    use_vector(500)
    question = "سؤال سري UNIQUE-QUESTION-TEXT"
    r = rag.answer(question, max_distance=1.0)
    assert r.status is Status.LLM_UNAVAILABLE and not r.refused
    assert r.answer is None and r.cited == [] and r.relevant        # sources yes, fabricated answer never
    assert [a.provider for a in r.attempts] == ["ollama", "gemini"] and not any(a.ok for a in r.attempts)
    assert "UNIQUE-QUESTION-TEXT" not in repr(r.attempts) + r.message   # errors never echo the question


def test_fallback_provider_is_reported(use_vector, monkeypatch):
    ref = use_vector(137)
    atts = [llm.Attempt("ollama", "llama3", False, "connection", "down"), llm.Attempt("gemini", "gemini-2.5-flash-lite", True)]
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(f"[{ref}]", "gemini", "gemini-2.5-flash-lite", True, atts))
    r = rag.answer("ما فضل الصدق؟", max_distance=1.0)
    assert r.status is Status.ANSWERED and r.fallback_used and r.provider == "gemini" and r.attempts[0].message == "down"


def test_invalid_question_never_reaches_retrieval(monkeypatch):
    monkeypatch.setattr(rag, "retrieve", lambda *a, **k: pytest.fail("must not retrieve"))
    assert rag.answer("   ").status is Status.INVALID_QUESTION


def test_wrong_dimension_embedder_is_detected(monkeypatch, use_vector):
    use_vector(0)
    from conftest import StoredVectorEmbedder
    from src import retriever
    monkeypatch.setattr(retriever, "get_embedder", lambda: StoredVectorEmbedder([0.1] * 512))
    with pytest.raises(IndexIncompatibleError):
        retrieve("x")
