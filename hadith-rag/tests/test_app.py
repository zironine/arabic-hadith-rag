"""End-to-end UI tests with Streamlit's AppTest, on the real index."""
import pytest
from streamlit.testing.v1 import AppTest

import config
from conftest import StoredVectorEmbedder, needs_real_index
from src import embedder, llm
from src.errors import EmbeddingModelError

pytestmark = needs_real_index
APP = str(config.ROOT / "app" / "app.py")


def _search(at: AppTest, question: str) -> AppTest:
    at.text_input(key="query").set_value(question)
    next(b for b in at.button if "Search Hadiths" in b.label).click()
    return at.run()


def _run(question: str = "ما فضل الصدق؟") -> AppTest:
    return _search(AppTest.from_file(APP, default_timeout=60).run(), question)


def _html(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


@pytest.fixture
def loaded_model(monkeypatch, use_vector, artifacts):
    ref = use_vector(137)
    fake = StoredVectorEmbedder(artifacts[0][137])
    monkeypatch.setattr(embedder, "embedder_loaded", lambda: True)
    monkeypatch.setattr(embedder, "get_embedder", lambda: fake)
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return ref


def test_answer_is_labelled_ai_generated_and_sources_are_original(loaded_model, monkeypatch):
    ref = loaded_model
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(
        f"The text is [{ref}].", "ollama", "llama3", False, [llm.Attempt("ollama", "llama3", True)]))
    at = _run()
    assert not at.exception
    page = _html(at)
    assert "AI-generated answer" in page and "class='ai'" in page
    assert "class='hrow" in page and ref.split(":")[1] in page and "Cited in the answer" in page
    assert "Relevant Results" in page and "Search Statistics" in page


def test_without_any_llm_the_app_shows_real_sources_and_a_clear_error(loaded_model):
    at = _run()
    assert not at.exception
    page = _html(at)
    assert "No answer could be generated" in page and "without an AI answer" in page
    assert "AI-generated answer" not in page                        # no AI answer block rendered
    assert page.count("class='hrow") >= 1
    assert "not reachable" in page and "No Gemini API key" in page


def test_fallback_use_is_disclosed_to_the_user(loaded_model, monkeypatch):
    ref = loaded_model
    atts = [llm.Attempt("ollama", "llama3", False, "connection", "Ollama is not reachable."), llm.Attempt("gemini", "gemini-2.5-flash-lite", True)]
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(f"[{ref}]", "gemini", "gemini-2.5-flash-lite", True, atts))
    page = _html(_run())
    assert "were sent to that service" in page and "Gemini (gemini-2.5-flash-lite)" in page


def test_nothing_close_enough_is_explained(loaded_model, monkeypatch, artifacts):
    """A query vector pointing away from every stored hadith (the negated vector of a real one)."""
    from src import retriever
    away = StoredVectorEmbedder(-artifacts[0][137])
    monkeypatch.setattr(retriever, "get_embedder", lambda: away)
    monkeypatch.setattr(llm, "generate", lambda *a, **k: pytest.fail("LLM must not be called"))
    at = _run()
    page = _html(at)
    assert not at.exception and "close enough" in page and "0 results found" in page


def test_embedding_model_failure_is_reported_not_crashed(monkeypatch):
    def boom():
        raise EmbeddingModelError("Could not load BAAI/bge-m3 (test).")
    monkeypatch.setattr(embedder, "embedder_loaded", lambda: False)
    monkeypatch.setattr(embedder, "get_embedder", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Could not load BAAI/bge-m3" in _html(at)
    at = _search(at, "ما فضل الصدق؟")
    assert not at.exception and "Search is unavailable" in _html(at)


def test_empty_question_is_handled(loaded_model):
    assert "Please type a question" in _html(_run("  "))


@pytest.mark.parametrize("page", ["Collection", "Settings", "Privacy Center", "Help"])
def test_every_page_renders(loaded_model, page):
    at = AppTest.from_file(APP, default_timeout=60).run()
    next(b for b in at.button if b.label == page).click()
    at.run()
    assert not at.exception and at.session_state["page"] == page


def test_reset_clears_the_result(loaded_model):
    at = _run()
    assert at.session_state["result"] is not None
    next(b for b in at.button if b.label == "Reset").click()
    at.run()
    assert at.session_state["result"] is None and at.text_input(key="query").value == ""
