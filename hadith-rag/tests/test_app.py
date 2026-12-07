"""End-to-end UI tests with Streamlit's AppTest, on the real index."""
import pytest
from streamlit.testing.v1 import AppTest

import config
from conftest import StoredVectorEmbedder, needs_real_index
from src import embedder, llm
from src.errors import EmbeddingModelError

pytestmark = needs_real_index
APP = str(config.ROOT / "app" / "app.py")


def _run(question: str = "ما فضل الصدق؟") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].set_value(question)
    at.button[0].click().run()
    return at


def _html(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


@pytest.fixture
def loaded_model(monkeypatch, use_vector, artifacts):
    ref = use_vector(137)
    fake = StoredVectorEmbedder(artifacts[0][137])
    monkeypatch.setattr(embedder, "embedder_loaded", lambda: True)
    monkeypatch.setattr(embedder, "get_embedder", lambda: fake)
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    return ref


def test_answer_is_labelled_ai_generated_and_sources_are_original(loaded_model, monkeypatch):
    ref = loaded_model
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(
        f"The text is [{ref}].", "ollama", "llama3", False, [llm.Attempt("ollama", "llama3", True)]))
    at = _run()
    assert not at.exception
    page = _html(at)
    assert "AI-generated answer" in page and "ai-answer" in page
    assert "source-card" in page and "not generated" in page and ref in page


def test_without_any_llm_the_app_shows_real_sources_and_a_clear_error(loaded_model):
    at = _run()
    assert not at.exception
    page = _html(at)
    assert "No answer could be generated" in page and "without an AI answer" in page
    assert "ai-answer" not in page.replace(".ai-answer", "")        # no AI answer block rendered
    assert page.count("class='source-card'") >= 1
    assert "not reachable" in page and "No OpenAI API key" in page


def test_fallback_use_is_disclosed_to_the_user(loaded_model, monkeypatch):
    ref = loaded_model
    atts = [llm.Attempt("ollama", "llama3", False, "connection", "Ollama is not reachable."), llm.Attempt("openai", "gpt-4", True)]
    monkeypatch.setattr(llm, "generate", lambda *a, **k: llm.Generation(f"[{ref}]", "openai", "gpt-4", True, atts))
    page = _html(_run())
    assert "were sent to that service" in page and "OpenAI (gpt-4)" in page


def test_embedding_model_failure_is_reported_not_crashed(monkeypatch):
    def boom():
        raise EmbeddingModelError("Could not load BAAI/bge-m3 (test).")
    monkeypatch.setattr(embedder, "embedder_loaded", lambda: False)
    monkeypatch.setattr(embedder, "get_embedder", boom)
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert "Could not load BAAI/bge-m3" in _html(at)
    at.text_input[0].set_value("ما فضل الصدق؟")
    at.button[0].click().run()
    assert not at.exception and "Search is unavailable" in _html(at)


def test_empty_question_is_handled(loaded_model):
    page = _html(_run("  "))
    assert "Please type a question" in page
