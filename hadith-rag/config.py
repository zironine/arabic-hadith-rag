"""Central configuration. Everything tunable lives here or in the environment (.env)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent


class ConfigError(ValueError):
    """Raised at import time when the environment contains an invalid value."""


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, str(default))
    try:
        return float(raw)
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None


# --------------------------------------------------------------------------- data
PROCESSED_DIR = Path(os.getenv("PROCESSED_DIR", ROOT / "data" / "processed"))
CSV_PATH = PROCESSED_DIR / "hadiths_1000.csv"                    # source dataset
EMB_NPY = PROCESSED_DIR / "hadith_embeddings.npy"                # (N, 1024) document embeddings
EMB_RECORDS = PROCESSED_DIR / "hadith_embedding_records.json"    # ids / documents / metadatas
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "chroma_db"))   # persistent vector index
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "hadiths_bge_m3_v1")

# ------------------------------------------------------------------- embeddings
# Fixed on purpose: the index was built with this model, so it must not be configurable.
EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024
EMBED_DEVICE = os.getenv("EMBED_DEVICE", "auto")      # auto | cpu | cuda
# Documents were embedded from the raw text (with harakat). Folding alef forms in the query would make it
# LESS similar to the documents, so query normalisation is off. Only enable it after re-indexing normalised text.
NORMALIZE_QUERY = os.getenv("NORMALIZE_QUERY", "false").lower() == "true"

# -------------------------------------------------------------------- retrieval
TOP_K = 5
# Cosine DISTANCE (0 = identical). Passages farther than this are never sent to the LLM.
# Calibrate with:  python -m eval.run_eval --sweep
MAX_DISTANCE = _env_float("MAX_DISTANCE", 0.55)

# -------------------------------------------------------------------------- LLM
PROVIDERS = ("ollama", "gemini")
LLM_PRIMARY = os.getenv("LLM_PRIMARY", "ollama").lower()
LLM_FALLBACK = os.getenv("LLM_FALLBACK", "gemini").lower()      # "none" disables the fallback
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
# The API key is read from GEMINI_API_KEY when needed. It is never stored or logged by this code.
LLM_TIMEOUT_S = _env_float("LLM_TIMEOUT_S", 120)

if LLM_PRIMARY not in PROVIDERS:
    raise ConfigError(f"LLM_PRIMARY must be one of {PROVIDERS}, got {LLM_PRIMARY!r}")
if LLM_FALLBACK not in PROVIDERS + ("none",):
    raise ConfigError(f"LLM_FALLBACK must be one of {PROVIDERS + ('none',)}, got {LLM_FALLBACK!r}")

# ---------------------------------------------------------------------- limits
MAX_QUESTION_CHARS = 500
MAX_CHARS_PER_HADITH_IN_PROMPT = 1200
GRADE = "Sahih"   # the dataset has no per-hadith grade; both collections are the two "Sahih" books
SUNNAH_URL_PREFIX = "https://sunnah.com/"
