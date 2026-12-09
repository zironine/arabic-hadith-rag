"""
The RAG pipeline.

  question -> validate -> embed (BGE-M3) -> retrieve top-k -> rank/filter by distance
           -> LLM (Ollama, falling back to OpenAI) -> verify citations -> RAGResult

Guarantees:
  * Hadith text shown to the user always comes from the dataset, never from the LLM.
  * A question with no sufficiently similar hadith is declined WITHOUT calling the LLM.
  * Every reference in the LLM's answer is checked against the retrieved passages; invented ones are removed,
    and an answer with no verifiable reference is withheld.
  * If no provider can generate, the retrieved passages are still returned, and the result says so plainly.
    No answer is ever fabricated.
  * Nothing about the question is logged or stored (see privacy.py).
"""
import re
from dataclasses import dataclass, field
from enum import Enum

import config
from src import llm
from src.llm import Attempt, LLMUnavailableError
from src.prompts import NOT_FOUND_EN, SYSTEM_PROMPT, USER_TEMPLATE, format_context
from src.retriever import Hadith, retrieve


class Status(str, Enum):
    ANSWERED = "answered"                          # grounded answer with verified citations
    NO_RELEVANT_HADITH = "no_relevant_hadith"      # nothing close enough in the index (LLM not called)
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"  # the LLM judged the passages do not answer the question
    UNVERIFIED_ANSWER = "unverified_answer"        # the LLM answered without a verifiable citation (withheld)
    LLM_UNAVAILABLE = "llm_unavailable"            # retrieval worked, no provider could generate
    INVALID_QUESTION = "invalid_question"


@dataclass
class RAGResult:
    status: Status
    answer: str | None = None                     # AI-generated text; None unless status == ANSWERED
    message: str = ""                             # human-readable explanation for any non-answer status
    candidates: list[Hadith] = field(default_factory=list)  # top-k retrieved (before the distance filter)
    relevant: list[Hadith] = field(default_factory=list)    # passages within the distance threshold
    cited: list[Hadith] = field(default_factory=list)       # verified citations in the answer
    provider: str = ""
    model: str = ""
    fallback_used: bool = False
    attempts: list[Attempt] = field(default_factory=list)   # per-provider outcome (no secrets, no question)
    fatwa_note: bool = False
    best_distance: float | None = None
    threshold: float = config.MAX_DISTANCE

    @property
    def refused(self) -> bool:
        """True when the system declined to answer (as opposed to being unable to generate)."""
        return self.status in (Status.NO_RELEVANT_HADITH, Status.INSUFFICIENT_EVIDENCE,
                               Status.UNVERIFIED_ANSWER, Status.INVALID_QUESTION)

    @property
    def reason(self) -> str:
        return self.status.value


# matches [bukhari:6297], [Muslim:700d], also sloppy forms like "Bukhari 6297" / "Muslim #12"
_CITE_RE = re.compile(r"\[?\s*\b(bukhari|muslim)\s*[:#]?\s*(\d{1,5}[a-z]{0,2})\b\s*\]?", re.IGNORECASE)
# Questions asking for a religious ruling -> we only show texts, and say so.
_FATWA_RE = re.compile(r"(هل يجوز|ما حكم|حكم |حلال|حرام|فتوى|is it (halal|haram|permissible)|"
                       r"ruling|fatwa|est-ce (halal|haram|permis))", re.IGNORECASE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def validate_question(question: str | None) -> tuple[str, str]:
    """Return (clean_question, error_message). error_message is empty when the question is acceptable."""
    q = _CONTROL_RE.sub(" ", question or "")
    q = re.sub(r"\s+", " ", q).strip()
    if len(re.findall(r"\w", q)) < 2:
        return "", "Please type a question (at least a couple of letters)."
    if len(q) > config.MAX_QUESTION_CHARS:
        return "", f"The question is too long ({len(q)} characters). The maximum is {config.MAX_QUESTION_CHARS}."
    return q, ""


def verify_citations(answer: str, retrieved: list[Hadith]) -> tuple[str, list[Hadith]]:
    """Keep only citations pointing to hadiths that were really retrieved. Returns (clean_answer, cited).
    An invented explicit reference such as "bukhari:999" is deleted from the text."""
    by_key = {h.key: h for h in retrieved}
    cited, seen = [], set()

    def _sub(m):
        key = f"{m.group(1).lower()}:{m.group(2).lower()}"
        if key in by_key:
            if key not in seen:
                seen.add(key)
                cited.append(by_key[key])
            return m.group(0)
        return "" if ":" in m.group(0) else m.group(0)   # unknown explicit ref -> removed; plain prose untouched

    return re.sub(r"[ \t]{2,}", " ", _CITE_RE.sub(_sub, answer)).strip(), cited


def retrieve_evidence(question: str, k: int = config.TOP_K,
                      max_distance: float | None = None) -> tuple[list[Hadith], list[Hadith]]:
    """Stages 3-5: embed, retrieve, rank and filter. Returns (candidates, relevant), best first."""
    max_distance = config.MAX_DISTANCE if max_distance is None else max_distance
    candidates = retrieve(question, k)
    return candidates, [h for h in candidates if h.distance <= max_distance]


def answer(question: str, k: int = config.TOP_K, provider: str | None = None, model: str | None = None,
           max_distance: float | None = None, allow_fallback: bool = True) -> RAGResult:
    """Run the full pipeline. Typed errors from retrieval (src.errors) propagate to the caller."""
    max_distance = config.MAX_DISTANCE if max_distance is None else max_distance
    question, problem = validate_question(question)
    if problem:
        return RAGResult(Status.INVALID_QUESTION, message=problem, threshold=max_distance)

    candidates, relevant = retrieve_evidence(question, k, max_distance)
    base = dict(candidates=candidates, relevant=relevant, threshold=max_distance,
                best_distance=candidates[0].distance if candidates else None,
                fatwa_note=bool(_FATWA_RE.search(question)))
    if not relevant:  # nothing close enough: decline deterministically, no LLM call
        return RAGResult(Status.NO_RELEVANT_HADITH, message=NOT_FOUND_EN, **base)

    prompt = USER_TEMPLATE.format(hadiths=format_context(relevant, config.MAX_CHARS_PER_HADITH_IN_PROMPT),
                                  question=question)
    try:
        gen = llm.generate(SYSTEM_PROMPT, prompt, provider, model, allow_fallback)
    except LLMUnavailableError as err:
        return RAGResult(Status.LLM_UNAVAILABLE, attempts=err.attempts,
                         message="No answer could be generated. The retrieved passages are shown without an AI answer.",
                         **base)
    gen_info = dict(provider=gen.provider, model=gen.model, fallback_used=gen.fallback_used, attempts=gen.attempts)

    if NOT_FOUND_EN.lower().rstrip(".") in gen.text.lower() and not _CITE_RE.search(gen.text):
        return RAGResult(Status.INSUFFICIENT_EVIDENCE, message=NOT_FOUND_EN, **gen_info, **base)

    clean, cited = verify_citations(gen.text, relevant)
    if not cited:
        return RAGResult(Status.UNVERIFIED_ANSWER, **gen_info, **base,
                         message="The model's answer cited no retrieved passage, so it was withheld.")
    return RAGResult(Status.ANSWERED, answer=clean, cited=cited, **gen_info, **base)
