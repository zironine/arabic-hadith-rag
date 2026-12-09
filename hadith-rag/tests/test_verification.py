"""Integrity checks: they pass on the real artifacts and FAIL when something is wrong."""
import json
import shutil

import chromadb
import numpy as np
import pytest

import config
from conftest import needs_real_index
from src import verification
from src.errors import IndexIncompatibleError
from src.index import IndexInfo, assert_compatible, open_collection


@needs_real_index
def test_real_dataset_embeddings_and_index_are_consistent():
    checks = verification.check_source_files() + verification.check_index_matches_files(open_collection())
    assert len(checks) >= 12 and all(c.ok for c in checks), [c for c in checks if not c.ok]


@needs_real_index
def test_misaligned_records_are_detected(tmp_path, monkeypatch):
    rec = json.loads(config.EMB_RECORDS.read_text(encoding="utf-8"))
    rec["ids"][0], rec["ids"][1] = rec["ids"][1], rec["ids"][0]
    bad = tmp_path / "records.json"
    bad.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "EMB_RECORDS", bad)
    failed = {c.name for c in verification.check_source_files() if not c.ok}
    assert "ids match dataset order" in failed


@needs_real_index
def test_wrong_embedding_matrix_is_detected(tmp_path, monkeypatch, artifacts):
    np.save(tmp_path / "e.npy", artifacts[0][:, :512])      # e.g. a different model's 512-d vectors
    monkeypatch.setattr(config, "EMB_NPY", tmp_path / "e.npy")
    assert "embedding matrix shape" in {c.name for c in verification.check_source_files() if not c.ok}


def test_index_built_with_another_dimension_or_model_is_rejected():
    with pytest.raises(IndexIncompatibleError):
        assert_compatible(IndexInfo("c", 10, 512, "cosine", None))
    with pytest.raises(IndexIncompatibleError):
        assert_compatible(IndexInfo("c", 10, 1024, "l2", None))
    with pytest.raises(IndexIncompatibleError):
        assert_compatible(IndexInfo("c", 10, 1024, "cosine", "some/other-model"))
    assert_compatible(IndexInfo("c", 10, 1024, "cosine", None))               # legacy index without a tag
    assert_compatible(IndexInfo("c", 10, 1024, "cosine", config.EMBED_MODEL))


@needs_real_index
def test_index_content_mismatch_is_detected(tmp_path, monkeypatch):
    work = tmp_path / "chroma"
    shutil.copytree(config.CHROMA_DIR, work)
    monkeypatch.setattr(config, "CHROMA_DIR", work)
    col = open_collection()
    first = col.get(limit=1)["ids"][0]
    col.update(ids=[first], metadatas=[{"collection": "tampered", "reference_id": "x:1", "reference": "", "hadith_id": first, "source_row": 0}])
    failed = {c.name for c in verification.check_index_matches_files(col) if not c.ok}
    assert "index metadata equals records" in failed
