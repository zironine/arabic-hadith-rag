"""
(Re)generate the document embeddings from the dataset with BAAI/bge-m3.
Only needed if hadith_embeddings.npy / hadith_embedding_records.json are missing or the dataset changed.

    python -m src.embed_from_csv        # CPU: ~10-20 min for 1000 hadiths; a GPU takes ~2 min
    python -m src.import_embeddings --force
"""
import json

import numpy as np
import pandas as pd

import config
from src.embedder import get_embedder
from src.records import build_records


def main() -> None:
    df = pd.read_csv(config.CSV_PATH, encoding="utf-8-sig")
    records = build_records(df)
    embedder = get_embedder()
    print(f"Embedding {len(df)} hadiths with {embedder.model_name} on {embedder.device} ...")
    emb = np.array(embedder.embed_documents(records["documents"]), dtype="float32")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(config.EMB_NPY, emb)
    config.EMB_RECORDS.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", config.EMB_NPY, emb.shape, "and", config.EMB_RECORDS)


if __name__ == "__main__":
    main()
