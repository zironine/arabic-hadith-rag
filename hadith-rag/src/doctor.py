"""
Health check for the whole system. Run it first whenever something looks wrong:

    python -m src.doctor              # dataset, embeddings, vector index, LLM providers (no model download)
    python -m src.doctor --embed      # + load BAAI/bge-m3, prove it reproduces the stored vectors, run a test search
    python -m src.doctor --llm-test   # + send a tiny test prompt (no user data) to each configured provider

Exit code 1 if a critical check fails (a missing LLM is only a warning: retrieval still works).
"""
import argparse
import sys

import config
from src import llm
from src.errors import HadithRAGError
from src.index import assert_compatible, index_info, open_collection
from src.verification import Check, check_embedding_model_parity, check_index_matches_files, check_source_files


def _show(title: str, checks: list[Check]) -> bool:
    print(f"\n{title}")
    good = True
    for c in checks:
        mark = "✅" if c.ok else ("❌" if c.critical else "⚠️ ")
        print(f"  {mark} {c.name}" + (f": {c.detail}" if c.detail else ""))
        good &= c.ok or not c.critical
    return good


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true", help="load the embedding model and verify it against the index")
    ap.add_argument("--llm-test", action="store_true", help="send a tiny test prompt to each configured provider")
    a = ap.parse_args()
    ok = True

    ok &= _show("1) Dataset and embedding files", check_source_files())

    idx_checks: list[Check] = []
    col = None
    try:
        col = open_collection()
        info = index_info(col)
        assert_compatible(info)
        idx_checks.append(Check("index opened", True, f"'{info.name}', {info.count} hadiths, {info.dim} dimensions, {info.space} distance"
                                + (f", built with {info.model_tag}" if info.model_tag else "")))
    except HadithRAGError as err:
        idx_checks.append(Check("index usable", False, err.user_message))
    if col is not None:
        idx_checks += check_index_matches_files(col)
    ok &= _show("2) Vector index", idx_checks)

    if a.embed:
        emb_checks = check_embedding_model_parity()
        if all(c.ok for c in emb_checks) and col is not None:
            from src.retriever import retrieve
            for q in ("الصدق", "fasting"):
                top = retrieve(q, 3)
                emb_checks.append(Check(f"test search «{q}»", True,
                                        "; ".join(f"{h.ref_id} ({h.distance:.3f})" for h in top)))
        ok &= _show("3) Embedding model (BAAI/bge-m3)", emb_checks)
    else:
        print("\n3) Embedding model: skipped (use --embed to load it and verify it against the index)")

    llm_checks = []
    for i, name in enumerate(llm.provider_chain()):
        good, detail = llm.provider_status(name)
        llm_checks.append(Check(f"{'primary' if i == 0 else 'fallback'}: {name}", good, detail, critical=False))
        if a.llm_test and good:
            try:
                g = llm.generate("Reply with the single word OK.", "OK?", provider=name)
                llm_checks.append(Check(f"{name} test generation", True, g.text[:40], critical=False))
            except HadithRAGError as err:
                llm_checks.append(Check(f"{name} test generation", False, getattr(err, 'attempts', [None])[0].message
                                        if getattr(err, 'attempts', None) else err.user_message, critical=False))
    if not any(c.ok for c in llm_checks):
        llm_checks.append(Check("answer generation", False,
                                "no provider available: the app still retrieves and shows sources, without an AI answer",
                                critical=False))
    _show("4) Answer generation", llm_checks)

    print("\nResult:", "all critical checks passed ✅" if ok else "problems found ❌")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
