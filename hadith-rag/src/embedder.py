"""
Query-time embedding with BAAI/bge-m3 (dense, 1024 dimensions, L2-normalised).

Must be configured exactly like the indexing run: SentenceTransformer('BAAI/bge-m3'), normalize_embeddings=True,
no instruction prefix, default max sequence length. The model is loaded once per process (thread-safe)
and reused for every query.
"""
import threading

import config
from src.errors import EmbeddingModelError

_lock = threading.Lock()
_embedder = None


class BGEM3Embedder:
    def __init__(self, model_name: str = config.EMBED_MODEL):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingModelError(
                "The 'sentence-transformers' package is not installed. Run: pip install -r requirements.txt") from exc
        device = None if config.EMBED_DEVICE == "auto" else config.EMBED_DEVICE
        try:
            self.model = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # network, disk, corrupted cache, CUDA...
            raise EmbeddingModelError(
                f"Could not load {model_name} ({type(exc).__name__}). The first run downloads about 2.3 GB, so an "
                "internet connection and free disk space are required; afterwards it works offline.") from exc
        self.model_name = model_name
        self.dim = int(self.model.get_sentence_embedding_dimension())
        if self.dim != config.EMBED_DIM:
            raise EmbeddingModelError(
                f"{model_name} produced {self.dim}-dimensional vectors; the index expects {config.EMBED_DIM}.")

    @property
    def device(self) -> str:
        return str(self.model.device)

    def embed_documents(self, texts: list[str], batch_size: int = 8, show_progress: bool = True) -> list[list[float]]:
        return self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=show_progress).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], convert_to_numpy=True, normalize_embeddings=True,
                                 show_progress_bar=False)[0].tolist()


def get_embedder() -> BGEM3Embedder:
    """Return the process-wide embedder, loading it on first use."""
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = BGEM3Embedder()
    return _embedder


def embedder_loaded() -> bool:
    return _embedder is not None
