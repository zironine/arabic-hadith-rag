"""
Answer-generation providers: Ollama (local) and OpenAI, with an explicit fallback.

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
    return config.OLLAMA_MODEL if provider == "ollama" else config.OPENAI_MODEL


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


# ----------------------------------------------------------------------------- OpenAI
def _openai(system: str, user: str, model: str) -> str:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise LLMProviderError("openai", "not_configured", "No OpenAI API key is configured (OPENAI_API_KEY).")
    try:
        import openai
    except ImportError:
        raise LLMProviderError("openai", "not_configured",
                               "The 'openai' package is not installed. Run: pip install openai") from None
    client = openai.OpenAI(api_key=key, timeout=config.LLM_TIMEOUT_S, max_retries=1)
    try:
        resp = client.chat.completions.create(
            model=model, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    except openai.AuthenticationError:
        raise LLMProviderError("openai", "auth", "The OpenAI API key was rejected. Check OPENAI_API_KEY.") from None
    except openai.PermissionDeniedError:
        raise LLMProviderError("openai", "auth", f"This API key is not allowed to use the model '{model}'.") from None
    except openai.NotFoundError:
        raise LLMProviderError("openai", "model_not_found",
                               f"The OpenAI model '{model}' does not exist or this key cannot access it.") from None
    except openai.RateLimitError:
        raise LLMProviderError("openai", "rate_limit", "OpenAI rate limit or quota reached. Try again later.") from None
    except openai.APITimeoutError:
        raise LLMProviderError("openai", "timeout", "OpenAI did not answer in time.") from None
    except openai.APIConnectionError:
        raise LLMProviderError("openai", "connection",
                               "Could not reach the OpenAI API. Check the internet connection.") from None
    except openai.BadRequestError as exc:
        kind = "context_length" if getattr(exc, "code", "") == "context_length_exceeded" else "api_error"
        msg = ("The retrieved passages are too long for this OpenAI model's context window."
               if kind == "context_length" else "OpenAI rejected the request (HTTP 400).")
        raise LLMProviderError("openai", kind, msg) from None
    except openai.APIStatusError as exc:
        raise LLMProviderError("openai", "api_error", f"OpenAI returned HTTP {exc.status_code}.") from None
    text = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not text:
        raise LLMProviderError("openai", "bad_response", "OpenAI returned an empty response.")
    return text


_CALLERS = {"ollama": _ollama, "openai": _openai}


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
    if not os.getenv("OPENAI_API_KEY", "").strip():
        return False, "no API key configured"
    return True, f"API key configured, model '{model}'"
