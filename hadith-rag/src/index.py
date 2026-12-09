"""Access to the persistent Chroma index (opening it, and checking it matches the embedding model)."""
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

import config
from src.errors import IndexIncompatibleError, IndexUnavailableError


@dataclass
class IndexInfo:
    name: str
    count: int
    dim: int | None
    space: str
    model_tag: str | None   # recorded at build time by import_embeddings (older indexes do not have it)


def get_client():
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR), settings=Settings(anonymized_telemetry=False))


def open_collection():
    """Open the hadith collection or raise a precise, user-presentable error."""
    if not config.CHROMA_DIR.exists():
        raise IndexUnavailableError(
            f"No vector index found at {config.CHROMA_DIR}. Run: python -m src.import_embeddings")
    try:
        col = get_client().get_collection(config.COLLECTION_NAME)
    except Exception as exc:
        raise IndexUnavailableError(
            f"Collection '{config.COLLECTION_NAME}' could not be opened ({type(exc).__name__}). "
            "Run: python -m src.import_embeddings") from exc
    if col.count() == 0:
        raise IndexUnavailableError("The vector index is empty. Run: python -m src.import_embeddings --force")
    return col


def index_info(col) -> IndexInfo:
    sample = col.get(limit=1, include=["embeddings"])
    dim = len(sample["embeddings"][0]) if len(sample["ids"]) else None
    meta = col.metadata or {}
    return IndexInfo(col.name, col.count(), dim, meta.get("hnsw:space", "l2"), meta.get("embedding_model"))


def assert_compatible(info: IndexInfo) -> None:
    """Fail loudly if the index could not have been produced by (or be queried with) BAAI/bge-m3."""
    if info.dim != config.EMBED_DIM:
        raise IndexIncompatibleError(
            f"The index stores {info.dim}-dimensional vectors but {config.EMBED_MODEL} produces {config.EMBED_DIM}. "
            "Rebuild the index: python -m src.import_embeddings --force")
    if info.space != "cosine":
        raise IndexIncompatibleError(f"The index uses '{info.space}' distance; cosine distance is required.")
    if info.model_tag and info.model_tag != config.EMBED_MODEL:
        raise IndexIncompatibleError(
            f"The index was built with '{info.model_tag}', not {config.EMBED_MODEL}. "
            "Rebuild it: python -m src.import_embeddings --force")
