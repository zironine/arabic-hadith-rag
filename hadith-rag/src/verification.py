"""
Integrity checks for the dataset, the embeddings and the vector index.

These are real checks on the real artifacts (no sample data): they are what `python -m src.doctor` runs, and
they prove that documents were indexed, and are queried, with the same embedding configuration.
"""
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from src.errors import EmbeddingModelError
from src.records import build_records


@dataclass
class Check:
    name: str
    ok: bool
    detail: str = ""
    critical: bool = True


def load_artifacts() -> tuple[np.ndarray, dict]:
    emb = np.load(config.EMB_NPY)
    rec = json.loads(config.EMB_RECORDS.read_text(encoding="utf-8"))
    return emb, rec


def check_source_files() -> list[Check]:
    """CSV <-> embeddings (.npy) <-> records (.json) must describe exactly the same hadiths, in the same order."""
    checks: list[Check] = []
    missing = [p.name for p in (config.CSV_PATH, config.EMB_NPY, config.EMB_RECORDS) if not p.exists()]
    if missing:
        return [Check("source files present", False, f"missing in {config.PROCESSED_DIR}: {', '.join(missing)}")]
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig")
    emb, rec = load_artifacts()
    n = len(df)
    checks.append(Check("dataset", True, f"{n} hadiths: " + ", ".join(f"{v} {k}" for k, v in df['collection'].value_counts().items())))
    checks.append(Check("embedding matrix shape", emb.ndim == 2 and emb.shape == (n, config.EMBED_DIM),
                        f"{emb.shape}, expected ({n}, {config.EMBED_DIM})"))
    norms = np.linalg.norm(emb, axis=1)
    checks.append(Check("embeddings normalised and finite", bool(np.isfinite(emb).all() and np.allclose(norms, 1, atol=1e-3)),
                        f"L2 norm range {norms.min():.4f}-{norms.max():.4f}"))
    lens = {k: len(v) for k, v in rec.items()}
    checks.append(Check("records consistent", len(set(lens.values())) == 1 and lens.get("ids") == n and len(set(rec["ids"])) == n,
                        f"{lens}"))
    expected = build_records(df)
    checks.append(Check("ids match dataset order", rec["ids"] == expected["ids"]))
    checks.append(Check("documents match dataset text", rec["documents"] == expected["documents"]))
    bad = sum(a != b for a, b in zip(rec["metadatas"], expected["metadatas"]))
    checks.append(Check("metadata matches dataset", bad == 0, f"{bad} differing records"))
    dup = int(df["reference_id"].duplicated().sum())
    checks.append(Check("unique citation references", dup == 0, f"{dup} duplicates"))
    return checks


def check_index_matches_files(col) -> list[Check]:
    """The Chroma index must hold exactly the vectors/documents/metadata in the source files."""
    emb, rec = load_artifacts()
    n = len(rec["ids"])
    got = col.get(include=["embeddings", "documents", "metadatas"])
    checks = [Check("index size", col.count() == n, f"{col.count()} in index, {n} in files")]
    if col.count() != n or set(got["ids"]) != set(rec["ids"]):
        checks.append(Check("index ids equal file ids", False))
        return checks
    pos = {i: k for k, i in enumerate(got["ids"])}
    order = [pos[i] for i in rec["ids"]]
    diff = float(np.abs(np.array(got["embeddings"])[order] - emb).max())
    checks.append(Check("index vectors equal embedding file", diff < 1e-5, f"max abs difference {diff:.2e}"))
    checks.append(Check("index documents equal records", [got["documents"][i] for i in order] == rec["documents"]))
    checks.append(Check("index metadata equals records", [got["metadatas"][i] for i in order] == rec["metadatas"]))
    wrong = 0   # every stored vector, used as a query, must retrieve its own hadith first
    for s in range(0, n, 100):
        res = col.query(query_embeddings=emb[s:s + 100].tolist(), n_results=1)
        wrong += sum(res["ids"][j][0] != rec["ids"][s + j] for j in range(len(res["ids"])))
    checks.append(Check("self-retrieval (nearest neighbour search)", wrong == 0, f"{n - wrong}/{n} hadiths retrieve themselves"))
    return checks


def check_embedding_model_parity(sample: int = 3, min_cosine: float = 0.98) -> list[Check]:
    """Re-embed a few real documents (shortest, median, longest) with the QUERY-time model and compare them with
    the stored vectors. If the index had been built with another model/configuration, this fails.
    Needs the model (downloads ~2.3 GB the first time)."""
    from src.embedder import get_embedder
    try:
        embedder = get_embedder()
    except EmbeddingModelError as err:
        return [Check("embedding model loads", False, err.user_message)]
    emb, rec = load_artifacts()
    order = np.argsort([len(d) for d in rec["documents"]])
    picks = [int(order[0]), int(order[len(order) // 2]), int(order[-1])][:sample]
    fresh = np.array(embedder.embed_documents([rec["documents"][i] for i in picks], batch_size=1, show_progress=False))
    cos = (fresh * emb[picks]).sum(axis=1)
    return [
        Check("embedding model loads", True, f"{embedder.model_name} on {embedder.device}, {embedder.dim} dimensions"),
        Check("query-time model reproduces stored vectors", bool((cos >= min_cosine).all()),
              "cosine similarity (shortest/median/longest document): " + ", ".join(f"{c:.4f}" for c in cos)),
    ]
