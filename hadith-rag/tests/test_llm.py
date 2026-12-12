"""Provider error handling, using genuine failures (closed port, missing key) and a real local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import config
from src import llm
from src.llm import LLMUnavailableError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")   # nothing listens on port 9
    monkeypatch.setattr(config, "LLM_PRIMARY", "ollama")
    monkeypatch.setattr(config, "LLM_FALLBACK", "gemini")


def _serve(status: int, body: dict):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_nothing_available_raises_with_every_reason():
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u")
    kinds = [(a.provider, a.kind) for a in e.value.attempts]
    assert kinds == [("ollama", "connection"), ("gemini", "not_configured")]
    assert all(not a.ok and a.message for a in e.value.attempts)


def test_pinned_provider_has_no_fallback():
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="ollama")
    assert [a.provider for a in e.value.attempts] == ["ollama"]


def test_ollama_success_and_model_missing_and_empty(monkeypatch):
    ok = _serve(200, {"message": {"content": " hello "}})
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{ok.server_port}")
    g = llm.generate("s", "u", provider="ollama")
    assert (g.text, g.provider, g.fallback_used) == ("hello", "ollama", False)

    missing = _serve(404, {"error": "model 'llama3' not found"})
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{missing.server_port}")
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="ollama")
    assert e.value.attempts[0].kind == "model_not_found" and "ollama pull" in e.value.attempts[0].message

    empty = _serve(200, {"message": {"content": "  "}})
    monkeypatch.setattr(config, "OLLAMA_URL", f"http://127.0.0.1:{empty.server_port}")
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="ollama")
    assert e.value.attempts[0].kind == "bad_response"


def _gemini_server(monkeypatch, status=200, body=None):
    """A real local HTTP server standing in for the Gemini endpoint."""
    if body is None:
        body = {"candidates": [{"content": {"parts": [{"text": " from gemini "}]}}]}
    srv = _serve(status, body)
    monkeypatch.setenv("GEMINI_API_KEY", "key-test-not-real")
    monkeypatch.setattr(llm, "_GEMINI_URL", f"http://127.0.0.1:{srv.server_port}/v1beta/models/{{model}}:generateContent")
    return srv


def _err(code, status, message):
    return {"error": {"code": code, "status": status, "message": message}}


@pytest.mark.parametrize("status,body,kind", [
    (400, _err(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key. key-test-not-real"), "auth"),
    (401, _err(401, "UNAUTHENTICATED", "bad key key-test-not-real"), "auth"),
    (403, _err(403, "PERMISSION_DENIED", "no"), "auth"),
    (404, _err(404, "NOT_FOUND", "model not found"), "model_not_found"),
    (429, _err(429, "RESOURCE_EXHAUSTED", "quota"), "rate_limit"),
    (400, _err(400, "INVALID_ARGUMENT", "The input token count exceeds the maximum number of tokens allowed"), "context_length"),
    (400, _err(400, "INVALID_ARGUMENT", "bad request"), "api_error"),
    (500, _err(500, "INTERNAL", "boom"), "api_error"),
    (200, {"candidates": []}, "bad_response"),
    (200, {"promptFeedback": {"blockReason": "SAFETY"}}, "bad_response"),
])
def test_gemini_errors_are_classified_and_never_leak_the_key(monkeypatch, status, body, kind):
    _gemini_server(monkeypatch, status, body)
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="gemini")
    attempt = e.value.attempts[0]
    assert attempt.kind == kind and "key-test" not in attempt.message


def test_gemini_connection_error_is_classified(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "key-test-not-real")
    monkeypatch.setattr(llm, "_GEMINI_URL", "http://127.0.0.1:9/v1beta/models/{model}:generateContent")
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="gemini")
    assert e.value.attempts[0].kind == "connection" and "key-test" not in e.value.attempts[0].message


def test_gemini_success_uses_the_default_model_and_strips_text(monkeypatch):
    _gemini_server(monkeypatch)
    g = llm.generate("s", "u", provider="gemini")
    assert (g.text, g.provider, g.model) == ("from gemini", "gemini", "gemini-2.5-flash-lite")


def test_fallback_to_gemini_when_ollama_is_down(monkeypatch):
    _gemini_server(monkeypatch, body={"candidates": [{"content": {"parts": [{"text": "answer from fallback"}]}}]})
    g = llm.generate("s", "u")
    assert g.provider == "gemini" and g.fallback_used and g.text == "answer from fallback"
    assert [(a.provider, a.ok) for a in g.attempts] == [("ollama", False), ("gemini", True)]


def test_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setattr(config, "LLM_FALLBACK", "none")
    _gemini_server(monkeypatch)
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u")
    assert [a.provider for a in e.value.attempts] == ["ollama"]


def test_provider_status_reports_real_state(monkeypatch):
    assert llm.provider_status("ollama")[0] is False
    assert llm.provider_status("gemini") == (False, "no API key configured")
    monkeypatch.setenv("GEMINI_API_KEY", "key-test-not-real")
    assert llm.provider_status("gemini")[0] is True
    assert llm._ollama_has_model(["llama3:latest"], "llama3")
    assert not llm._ollama_has_model(["llama3.1:8b"], "llama3")
    assert llm._ollama_has_model(["llama3:8b"], "llama3:8b") and not llm._ollama_has_model(["llama3:latest"], "llama3:8b")
