"""Provider error handling, using genuine failures (closed port, missing key) and a real local HTTP server."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx
import openai
import pytest

import config
from src import llm
from src.llm import LLMUnavailableError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(config, "OLLAMA_URL", "http://127.0.0.1:9")   # nothing listens on port 9
    monkeypatch.setattr(config, "LLM_PRIMARY", "ollama")
    monkeypatch.setattr(config, "LLM_FALLBACK", "openai")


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
    assert kinds == [("ollama", "connection"), ("openai", "not_configured")]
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


def _openai_client(monkeypatch, exc=None, text="from openai"):
    def create(**kw):
        if exc:
            raise exc
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(openai, "OpenAI", lambda **kw: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))


_REQ = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _resp(code):
    return httpx.Response(code, request=_REQ)


@pytest.mark.parametrize("exc,kind", [
    (openai.AuthenticationError("bad key sk-test-not-real", response=_resp(401), body=None), "auth"),
    (openai.PermissionDeniedError("no", response=_resp(403), body=None), "auth"),
    (openai.NotFoundError("no model", response=_resp(404), body=None), "model_not_found"),
    (openai.RateLimitError("slow down", response=_resp(429), body=None), "rate_limit"),
    (openai.APITimeoutError(request=_REQ), "timeout"),
    (openai.APIConnectionError(request=_REQ), "connection"),
    (openai.BadRequestError("ctx", response=_resp(400), body={"code": "context_length_exceeded"}), "context_length"),
    (openai.InternalServerError("boom", response=_resp(500), body=None), "api_error"),
])
def test_openai_errors_are_classified_and_never_leak_the_key(monkeypatch, exc, kind):
    _openai_client(monkeypatch, exc)
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u", provider="openai")
    attempt = e.value.attempts[0]
    assert attempt.kind == kind and "sk-test" not in attempt.message


def test_fallback_to_openai_when_ollama_is_down(monkeypatch):
    _openai_client(monkeypatch, text="answer from fallback")
    g = llm.generate("s", "u")
    assert g.provider == "openai" and g.fallback_used and g.text == "answer from fallback"
    assert [(a.provider, a.ok) for a in g.attempts] == [("ollama", False), ("openai", True)]


def test_fallback_can_be_disabled(monkeypatch):
    monkeypatch.setattr(config, "LLM_FALLBACK", "none")
    _openai_client(monkeypatch)
    with pytest.raises(LLMUnavailableError) as e:
        llm.generate("s", "u")
    assert [a.provider for a in e.value.attempts] == ["ollama"]


def test_provider_status_reports_real_state(monkeypatch):
    assert llm.provider_status("ollama")[0] is False
    assert llm.provider_status("openai") == (False, "no API key configured")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    assert llm.provider_status("openai")[0] is True
    assert llm._ollama_has_model(["llama3:latest"], "llama3")
    assert not llm._ollama_has_model(["llama3.1:8b"], "llama3")
    assert llm._ollama_has_model(["llama3:8b"], "llama3:8b") and not llm._ollama_has_model(["llama3:latest"], "llama3:8b")
