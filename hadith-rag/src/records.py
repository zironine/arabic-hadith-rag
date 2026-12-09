"""
The indexed document/metadata format, defined in ONE place.
Used when (re)generating embeddings, when verifying the index, and by the retriever to parse documents back.
"""
import re

import pandas as pd

DOC_AR = "Arabic Hadith:\n"
DOC_EN = "\n\nEnglish Translation:\n"


def prepare_document(row) -> str:
    arabic = str(row["Arabic_Text"]).strip()
    english = row["English_Text"]
    english = "" if pd.isna(english) or not str(english).strip() else str(english).strip()
    document = f"{DOC_AR}{arabic}"
    if english:
        document += f"{DOC_EN}{english}"
    return document


def prepare_metadata(row) -> dict:
    metadata = {
        "collection": str(row["collection"]),
        "reference": str(row["Reference"]),          # https://sunnah.com/bukhari:6297
        "reference_id": str(row["reference_id"]),    # bukhari:6297   <- THE citation key
        "hadith_id": str(row["hadith_id"]),
        "source_row": int(row["source_row"]),
    }
    for field in ["Chapter_Number", "Chapter_Title_Arabic_Clean", "Chapter_Title_English_Clean", "In-book reference"]:
        value = row[field]
        if pd.notna(value) and str(value).strip():
            metadata[field] = int(value) if field == "Chapter_Number" else str(value)
    return metadata


def build_records(df: pd.DataFrame) -> dict:
    return {
        "ids": df["hadith_id"].astype(str).tolist(),
        "documents": df.apply(prepare_document, axis=1).tolist(),
        "metadatas": [prepare_metadata(r) for _, r in df.iterrows()],
    }


def parse_document(doc: str) -> tuple[str, str]:
    """'Arabic Hadith:\\n...\\n\\nEnglish Translation:\\n...' -> (arabic, english)"""
    body = doc[len(DOC_AR):] if doc.startswith(DOC_AR) else doc
    if DOC_EN in body:
        ar, en = body.split(DOC_EN, 1)
        return ar.strip(), en.strip()
    return body.strip(), ""


def split_ref(reference_id: str) -> tuple[str, str]:
    """'muslim:700d' -> ('muslim', '700d')"""
    short, _, num = reference_id.partition(":")
    return short.lower(), num
