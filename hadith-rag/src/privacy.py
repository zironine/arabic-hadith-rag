"""
PRIVACY LAYER  (your responsibility in the project)

Rule: a user's question lives only in RAM, for the duration of one request.
It is never written to disk, to logs, to a database, to telemetry, or to a cache.

harden() is called automatically when `src` is imported. It:
  1. disables Chroma / Streamlit / HuggingFace telemetry,
  2. silences every library logger that could echo a request,
  3. installs a logging filter as a last line of defence.
"""
import logging
import os

_QUIET_LOGGERS = ["httpx", "httpcore", "urllib3", "chromadb", "sentence_transformers",
                  "openai", "requests", "huggingface_hub", "streamlit"]


class _DropEverythingBelowWarning(logging.Filter):
    """Last line of defence: never let INFO/DEBUG records through."""
    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno >= logging.WARNING


def harden() -> None:
    # 1. telemetry off
    os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")            # chromadb
    os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")            # huggingface
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    # 2. quiet loggers
    logging.getLogger().setLevel(logging.WARNING)
    for name in _QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)

    # 3. filter on root handlers
    flt = _DropEverythingBelowWarning()
    root = logging.getLogger()
    root.addFilter(flt)
    for h in root.handlers:
        h.addFilter(flt)


def safe_log_event(event: str) -> None:
    """The ONLY allowed logging helper. It takes a fixed event name, never user text.
    e.g. safe_log_event("query_answered"). Do not pass questions/answers/hadith ids here."""
    logging.getLogger("hadith_rag").warning("event=%s", event)
