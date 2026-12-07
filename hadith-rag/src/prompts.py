"""Prompts. The model may only use the retrieved passages and must cite them in a verifiable format."""
from src.text_utils import strip_tashkeel

NOT_FOUND_EN = "Not found in the provided Hadiths."
NOT_FOUND_AR = "لم يرد في الأحاديث المتوفرة."

SYSTEM_PROMPT = f"""You are a careful assistant that helps people find Hadiths in a fixed collection.
Rules (never break them):
1. Use ONLY the Hadiths provided below. Never use outside knowledge, and never quote a Hadith that is not provided.
2. Cite every Hadith you rely on with its reference exactly as shown, in square brackets, e.g. [bukhari:6297] or [muslim:700d].
3. Do NOT interpret, explain religious rulings, or give a fatwa. Do NOT add opinions. Only say what the provided texts state.
4. Never invent, complete, or paraphrase beyond the provided text. The original Hadith text will be displayed separately.
5. If the provided Hadiths only partly answer the question, say so and cite only what is relevant.
6. If they do not answer the question at all, reply with exactly: {NOT_FOUND_EN}
7. Be brief and respectful. Reply in the same language as the question (Arabic, English or French).
   Keep the bracketed references exactly as given."""

USER_TEMPLATE = """Hadiths:
{hadiths}

Question: {question}

Answer (with Hadith references):"""


def format_context(hadiths, max_chars: int) -> str:
    blocks = []
    for h in hadiths:
        blocks.append(f"{h.tag} ({h.collection}, {h.in_book})\n"
                      f"Arabic: {strip_tashkeel(h.arabic)[:max_chars]}\n"   # no harakat -> fewer tokens
                      f"English: {h.english[:max_chars]}")
    return "\n\n".join(blocks)
