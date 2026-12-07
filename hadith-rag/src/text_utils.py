"""Arabic text helpers. Shared by indexing (documents) and retrieval (queries):
the question MUST be normalised exactly like the documents were, or retrieval gets worse."""
import re
import unicodedata

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")  # harakat + tatweel
_INVISIBLE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")
_ALEF = re.compile("[إأآٱ]")


def clean_raw(text: str) -> str:
    """Fix artefacts from the scraped JSON (literal '\\n', '\\\"', invisible marks, ‏.‏ …)."""
    text = text or ""
    text = text.replace("\\n", " ").replace('\\"', '"').replace("\n", " ")
    text = _INVISIBLE.sub("", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    return re.sub(r"\s+", " ", text).strip()


def strip_tashkeel(text: str) -> str:
    """Remove harakat only (cheaper tokens for the LLM prompt; keeps letters unchanged)."""
    return _TASHKEEL.sub("", clean_raw(text))


def normalize_arabic(text: str) -> str:
    """For EMBEDDING / SEARCH only (keep the original with harakat for DISPLAY)."""
    text = unicodedata.normalize("NFKC", clean_raw(text))
    text = _TASHKEEL.sub("", text)
    text = _ALEF.sub("ا", text)
    text = text.replace("ى", "ي")
    return re.sub(r"\s+", " ", text).strip()


def has_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))
