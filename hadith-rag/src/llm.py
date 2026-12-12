"""
Answer-generation providers: Ollama (local) and Gemini, with an explicit fallback.

  * Every failure is classified (connection, model missing, bad credentials, rate limit, timeout, ...)
    and turned into a message that is safe to show: it never contains the question or any secret.
  * If the primary provider fails, the configured fallback is tried. If both fail, LLMUnavailableError is
    raised. Nothing here ever invents an answer.
  * Retrieval does not depend on this module, so sources stay inspectable when generation is down.
"""
import os
from dataclasses import dataclass, field

import requests

import config
from src.errors import HadithRAGError


class LLMProviderError(HadithRAGError):
    """One provider failed. `kind` is a stable machine-readable category."""
    def __init__(self, provider: str, kind: str, user_message: str):
        super().__init__(user_message)
        self.provider, self.kind = provider, kind


@dataclass
class Attempt:
    provider: str
    model: str
    ok: bool
    kind: str = ""
    message: str = ""


class LLMUnavailableError(HadithRAGError):
    user_message = "No answer-generation provider is available."

    def __init__(self, attempts: list[Attempt]):
        super().__init__()
        self.attempts = attempts


@dataclass
class Generation:
    text: str
    provider: str
    model: str
    fallback_used: bool
    attempts: list[Attempt] = field(default_factory=list)


def default_model(provider: str) -> str:
    return config.OLLAMA_MODEL if provider == "ollama" else config.GEMINI_MODEL


# ----------------------------------------------------------------------------- Ollama
def _ollama(system: str, user: str, model: str) -> str:
    url = f"{config.OLLAMA_URL}/api/chat"
    try:
        r = requests.post(url, json={
            "model": model, "stream": False,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "options": {"temperature": 0, "num_ctx": config.OLLAMA_NUM_CTX}}, timeout=config.LLM_TIMEOUT_S)
    except requests.ConnectionError:
        raise LLMProviderError("ollama", "connection",
                               f"Ollama is not reachable at {config.OLLAMA_URL}. Start it (ollama serve) and try again.") from None
    except requests.Timeout:
        raise LLMProviderError("ollama", "timeout",
                               f"Ollama did not answer within {config.LLM_TIMEOUT_S:.0f} s. "
                               "The model may still be loading, or the machine is too slow for it.") from None
    if r.status_code == 404:
        raise LLMProviderError("ollama", "model_not_found",
                               f"The Ollama model '{model}' is not installed. Run: ollama pull {model}")
    if r.status_code != 200:
        raise LLMProviderError("ollama", "api_error", f"Ollama returned HTTP {r.status_code}.")
    try:
        text = (r.json().get("message") or {}).get("content", "").strip()
    except ValueError:
        text = ""
    if not text:
        raise LLMProviderError("ollama", "bad_response", "Ollama returned an empty response.")
    return text


# ----------------------------------------------------------------------------- Gemini
_GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


def _gemini(system: str, user: str, model: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise LLMProviderError("gemini", "not_configured", "No Gemini API key is configured (GEMINI_API_KEY).")
    try:
        # The key goes in a header, never in the URL, so it cannot end up in an error message.
        r = requests.post(
            _GEMINI_URL.format(model=model),
            headers={"x-goog-api-key": key, "Content-Type": "application/json"},
            json={"systemInstruction": {"parts": [{"text": system}]},
                  "contents": [{"role": "user", "parts": [{"text": user}]}],
                  "generationConfig": {"temperature": 0}},
            timeout=config.LLM_TIMEOUT_S)
    except requests.Timeout:
        raise LLMProviderError("gemini", "timeout", "Gemini did not answer in time.") from None
    except requests.ConnectionError:
        raise LLMProviderError("gemini", "connection",
                               "Could not reach the Gemini API. Check the internet connection.") from None
    try:
        body = r.json()
    except ValueError:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    err = err if isinstance(err, dict) else {}
    err_text = f"{err.get('status', '')} {err.get('message', '')}".lower()
    if r.status_code != 200:
        if r.status_code in (401, 403) or "api key not valid" in err_text or "api_key_invalid" in err_text:
            if r.status_code == 403 and "model" in err_text:
                raise LLMProviderError("gemini", "auth", f"This API key is not allowed to use the model '{model}'.")
            raise LLMProviderError("gemini", "auth", "The Gemini API key was rejected. Check GEMINI_API_KEY.")
        if r.status_code == 404:
            raise LLMProviderError("gemini", "model_not_found",
                                   f"The Gemini model '{model}' does not exist or this key cannot access it.")
        if r.status_code == 429:
            raise LLMProviderError("gemini", "rate_limit", "Gemini rate limit or quota reached. Try again later.")
        if r.status_code == 400:
            too_long = "token" in err_text and ("exceed" in err_text or "too long" in err_text or "limit" in err_text)
            if too_long:
                raise LLMProviderError("gemini", "context_length",
                                       "The retrieved passages are too long for this Gemini model's context window.")
            raise LLMProviderError("gemini", "api_error", "Gemini rejected the request (HTTP 400).")
        raise LLMProviderError("gemini", "api_error", f"Gemini returned HTTP {r.status_code}.")
    cands = body.get("candidates") if isinstance(body, dict) else None
    parts = (((cands or [{}])[0].get("content") or {}).get("parts") or []) if cands else []
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
    if not text:
        raise LLMProviderError("gemini", "bad_response", "Gemini returned an empty response.")
    return text


_CALLERS = {"ollama": _ollama, "gemini": _gemini}


# ----------------------------------------------------------------------------- public API
def provider_chain(provider: str | None = None, allow_fallback: bool = True) -> list[str]:
    """Providers to try, in order. `provider` pins a single provider (no fallback)."""
    if provider:
        return [provider]
    chain = [config.LLM_PRIMARY]
    if allow_fallback and config.LLM_FALLBACK not in ("none", config.LLM_PRIMARY):
        chain.append(config.LLM_FALLBACK)
    return chain


def generate(system: str, user: str, provider: str | None = None, model: str | None = None,
             allow_fallback: bool = True) -> Generation:
    """Generate text with the primary provider, falling back if it fails. Raises LLMUnavailableError."""
    attempts: list[Attempt] = []
    chain = provider_chain(provider, allow_fallback)
    for i, name in enumerate(chain):
        used_model = model if (model and (provider or i == 0)) else default_model(name)
        try:
            text = _CALLERS[name](system, user, used_model)
        except LLMProviderError as err:
            attempts.append(Attempt(name, used_model, False, err.kind, err.user_message))
            continue
        attempts.append(Attempt(name, used_model, True))
        return Generation(text, name, used_model, fallback_used=i > 0, attempts=attempts)
    raise LLMUnavailableError(attempts)


def _ollama_has_model(installed: list[str], wanted: str) -> bool:
    """'llama3' matches 'llama3:latest' / 'llama3:8b'; 'llama3:8b' must match exactly."""
    if ":" in wanted:
        return wanted in installed
    return any(n == wanted or n.split(":")[0] == wanted for n in installed)


def provider_status(provider: str, model: str | None = None) -> tuple[bool, str]:
    """Cheap health check for the UI/doctor. Sends no user content. (ok, short description)."""
    model = model or default_model(provider)
    if provider == "ollama":
        try:
            r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=4)
            names = [m.get("name", "") for m in r.json().get("models", [])]
        except (requests.RequestException, ValueError):
            return False, f"not reachable at {config.OLLAMA_URL}"
        if not _ollama_has_model(names, model):
            return False, f"running, but model '{model}' is not installed (ollama pull {model})"
        return True, f"model '{model}' ready"
    if not os.getenv("GEMINI_API_KEY", "").strip():
        return False, "no API key configured"
    return True, f"API key configured, model '{model}'"
