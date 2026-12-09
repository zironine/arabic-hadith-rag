"""Dense retrieval: question -> BGE-M3 embedding -> nearest hadiths in Chroma (cosine distance)."""
from dataclasses import dataclass

import config
from src.embedder import get_embedder
from src.errors import IndexIncompatibleError
from src.index import assert_compatible, index_info, open_collection
from src.records import parse_document
from src.text_utils import clean_raw, has_arabic, normalize_arabic


@dataclass
class Hadith:
    ref_id: str          # "bukhari:6297" / "muslim:700d" (official sunnah.com reference = citation key)
    collection: str      # "Sahih al-Bukhari"
    url: str             # https://sunnah.com/bukhari:6297 (only kept if it points to sunnah.com)
    in_book: str         # "Book 79, Hadith 69"
    chapter_en: str
    chapter_ar: str
    arabic: str          # original Arabic text, from the dataset
    english: str         # original English translation, from the dataset
    distance: float      # cosine distance to the question, 0 = identical
    grade: str = config.GRADE

    @property
    def tag(self) -> str:
        """Citation format the LLM must use, e.g. [bukhari:6297]."""
        return f"[{self.ref_id}]"

    @property
    def key(self) -> str:
        return self.ref_id.lower()


_col = None
_dim_checked = False


def _collection():
    """Open the index once, and verify it is compatible with the embedding model."""
    global _col, _dim_checked
    if _col is None:
        col = open_collection()
        assert_compatible(index_info(col))
        _col, _dim_checked = col, True
    return _col


def reset_cache() -> None:
    """Forget the opened collection (after the index has been rebuilt, and in tests)."""
    global _col, _dim_checked
    _col, _dim_checked = None, False


def prepare_query(question: str) -> str:
    q = clean_raw(question)
    if config.NORMALIZE_QUERY and has_arabic(q):
        q = normalize_arabic(q)
    return q


def _safe_url(url: str) -> str:
    return url if url.startswith(config.SUNNAH_URL_PREFIX) else ""


def retrieve(question: str, k: int = config.TOP_K) -> list[Hadith]:
    """Return the k nearest hadiths, best first. Raises typed errors (see src.errors)."""
    col = _collection()
    qvec = get_embedder().embed_query(prepare_query(question))
    if len(qvec) != config.EMBED_DIM:
        raise IndexIncompatibleError(f"The query embedding has {len(qvec)} dimensions, expected {config.EMBED_DIM}.")
    res = col.query(query_embeddings=[qvec], n_results=min(k, col.count()))
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        arabic, english = parse_document(doc)
        hits.append(Hadith(
            ref_id=meta["reference_id"], collection=meta["collection"], url=_safe_url(meta.get("reference", "")),
            in_book=meta.get("In-book reference", ""),
            chapter_en=meta.get("Chapter_Title_English_Clean", ""), chapter_ar=meta.get("Chapter_Title_Arabic_Clean", ""),
            arabic=clean_raw(arabic), english=clean_raw(english), distance=max(0.0, float(dist))))
    return sorted(hits, key=lambda h: h.distance)
