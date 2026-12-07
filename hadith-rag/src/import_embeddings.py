"""
Load the document embeddings into the persistent Chroma index (cosine distance).

    python -m src.import_embeddings            # builds the index only if it is missing or does not match the files
    python -m src.import_embeddings --force    # always rebuild

Inputs : data/processed/hadith_embeddings.npy + hadith_embedding_records.json
Output : chroma_db/  (collection "hadiths_bge_m3_v1")
"""
import argparse

import config
from src.errors import HadithRAGError
from src.index import get_client, open_collection
from src.verification import check_index_matches_files, check_source_files, load_artifacts


def index_is_current() -> bool:
    try:
        return all(c.ok for c in check_index_matches_files(open_collection()))
    except HadithRAGError:
        return False


def main(force: bool = False) -> None:
    problems = [c for c in check_source_files() if not c.ok]
    if problems:
        raise SystemExit("Cannot build the index, the source files are inconsistent:\n"
                         + "\n".join(f"  - {c.name}: {c.detail}" for c in problems))
    if not force and index_is_current():
        print(f"The index at {config.CHROMA_DIR} already matches the embedding files: nothing to do. "
              "(Use --force to rebuild.)")
        return

    emb, rec = load_artifacts()
    n = len(rec["ids"])
    client = get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    col = client.create_collection(config.COLLECTION_NAME,
                                   metadata={"hnsw:space": "cosine", "embedding_model": config.EMBED_MODEL})
    for s in range(0, n, 100):
        e = min(s + 100, n)
        col.add(ids=rec["ids"][s:e], documents=rec["documents"][s:e],
                metadatas=rec["metadatas"][s:e], embeddings=emb[s:e].tolist())
        print(f"Inserted {e}/{n}")
    failed = [c for c in check_index_matches_files(col) if not c.ok]
    if failed:
        raise SystemExit("Index built but verification failed: " + "; ".join(c.name for c in failed))
    print(f"Done. '{config.COLLECTION_NAME}' holds {col.count()} hadiths at {config.CHROMA_DIR} (verified).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="rebuild even if the index already matches")
    main(ap.parse_args().force)
