"""
Privacy test (PASS/FAIL). Method:
  1. ask a question that contains a unique random CANARY string (through the real pipeline),
  2. search every place the question could have leaked for that string: the project folder (including the
     chroma_db sqlite files), temp dirs, Streamlit/Chroma config dirs, any extra paths, and everything printed
     to stdout/stderr during the request,
  3. PASS only if the canary is found nowhere.

    python -m eval.privacy_test
    python -m eval.privacy_test --extra ~/.ollama/logs        # also scan the LLM server's logs
    python -m eval.privacy_test --selftest-leak               # positive control: must report FAIL

If the LLM is unreachable the test still covers retrieval, the error paths and the logs.
"""
import argparse
import contextlib
import io
import sys
import tempfile
import uuid
from pathlib import Path

import config
from src import rag
from src.errors import HadithRAGError

SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", "huggingface", "torch"}


def scan(needle: bytes, roots: list[Path]) -> list[str]:
    leaks = []
    for root in roots:
        if not root.exists():
            continue
        files = [root] if root.is_file() else (p for p in root.rglob("*") if p.is_file())
        for p in files:
            if any(s in p.parts for s in SKIP_DIRS) or p.stat().st_size > 200_000_000:
                continue
            try:
                with open(p, "rb") as f:
                    while chunk := f.read(8_000_000):
                        if needle in chunk:
                            leaks.append(str(p))
                            break
            except OSError:
                pass
    return leaks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None, choices=config.PROVIDERS, help="default: automatic with fallback")
    ap.add_argument("--model", default=None)
    ap.add_argument("--selftest-leak", action="store_true", help="deliberately leak the canary to prove the scanner works")
    ap.add_argument("--extra", nargs="*", default=[], help="extra dirs/files to scan (e.g. server logs)")
    a = ap.parse_args()

    canary = f"CANARY{uuid.uuid4().hex[:12]}"
    question = f"ما فضل الصدق {canary}"
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            res = rag.answer(question, provider=a.provider, model=a.model)
    except HadithRAGError as exc:
        print(f"Cannot run the test: {exc.user_message}", file=sys.stderr)
        return 2

    leak_file = config.ROOT / ".leak_selftest.txt"
    if a.selftest_leak:
        leak_file.write_text(question, encoding="utf-8")
    leaks = ["stdout/stderr"] if canary in out.getvalue() + err.getvalue() else []
    roots = [config.ROOT, Path(tempfile.gettempdir()), Path.home() / ".streamlit", Path.home() / ".cache" / "chroma",
             *[Path(p).expanduser() for p in a.extra]]
    leaks += scan(canary.encode(), roots)
    leak_file.unlink(missing_ok=True)

    print(f"Pipeline outcome during the test: {res.status.value}")
    print("PRIVACY TEST:", "PASS ✅ (the question was found nowhere)" if not leaks else f"FAIL ❌ found in: {leaks}")
    return 1 if leaks else 0


if __name__ == "__main__":
    sys.exit(main())
