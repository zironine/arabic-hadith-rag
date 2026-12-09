"""
Test fixtures.

The tests run against the REAL dataset, embedding file and Chroma index. The only thing replaced is the BGE-M3
model: `StoredVectorEmbedder` returns the stored embedding of a real hadith as the "query vector", so retrieval,
ranking, parsing and the pipeline are exercised on real data without downloading a 2.3 GB model.
Everything about the model itself is checked by `python -m src.doctor --embed`.
"""
import json

import numpy as np
import pytest

import config
from src import embedder, retriever

REAL = config.EMB_NPY.exists() and config.EMB_RECORDS.exists() and config.CHROMA_DIR.exists()
needs_real_index = pytest.mark.skipif(not REAL, reason="real embeddings / index not present")


class StoredVectorEmbedder:
    """Stands in for BGE-M3 in tests: returns the stored vector of one real hadith."""
    model_name, dim, device = config.EMBED_MODEL, config.EMBED_DIM, "test"

    def __init__(self, vector):
        self.vector = list(map(float, vector))

    def embed_query(self, text):
        return self.vector


@pytest.fixture(scope="session")
def artifacts():
    if not REAL:
        pytest.skip("real embeddings / index not present")
    emb = np.load(config.EMB_NPY)
    rec = json.loads(config.EMB_RECORDS.read_text(encoding="utf-8"))
    return emb, rec


@pytest.fixture
def use_vector(monkeypatch, artifacts):
    """use_vector(i): make every query embed to the stored vector of hadith #i (and return its reference_id)."""
    emb, rec = artifacts

    def _use(i: int) -> str:
        fake = StoredVectorEmbedder(emb[i])
        monkeypatch.setattr(retriever, "get_embedder", lambda: fake)
        monkeypatch.setattr(embedder, "get_embedder", lambda: fake)
        retriever.reset_cache()
        return rec["metadatas"][i]["reference_id"]

    return _use
