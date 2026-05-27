"""Live end-to-end check against the real OrcaRouter API (shared-notes Rule 4.2).

Usage
-----
    # Get a key at https://www.orcarouter.ai/console
    set ORCAROUTER_API_KEY=sk-orca-...        # Windows (PowerShell: $env:ORCAROUTER_API_KEY=...)
    export ORCAROUTER_API_KEY=sk-orca-...     # macOS / Linux

    python scripts/orcarouter-live-test.py

This talks to OrcaRouter over the network using your real key and runs five
cases: list models, non-streaming chat, streaming chat, a 401 (bad key) path,
and a bad-model error path. Each case prints PASS/FAIL plus a snippet of the
real response.
"""

import os
import sys

# Use the connection exactly as a Streamlit app would, but without a running
# Streamlit server (we only exercise the underlying OpenAI client paths).
from st_orcarouter import OrcaRouterConnection

MODEL = os.environ.get("ORCAROUTER_TEST_MODEL", "orcarouter/auto")


def _result(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    return ok


def main() -> int:
    key = os.environ.get("ORCAROUTER_API_KEY")
    if not key:
        print("Set ORCAROUTER_API_KEY first. Get one at https://www.orcarouter.ai/console")
        return 2

    conn = OrcaRouterConnection("orcarouter", api_key=key)
    passed = True

    # 1. list_models
    try:
        models = conn.list_models(ttl=None)
        passed &= _result("list_models", bool(models), f"{len(models)} chat models, e.g. {models[:3]}")
    except Exception as e:  # noqa: BLE001
        passed &= _result("list_models", False, repr(e))

    # 2. non-streaming chat
    try:
        text = conn.chat("Reply with exactly: pong", model=MODEL)
        passed &= _result("chat (non-stream)", bool(text), repr(text[:80]))
    except Exception as e:  # noqa: BLE001
        passed &= _result("chat (non-stream)", False, repr(e))

    # 3. streaming chat
    try:
        chunks = list(conn.stream("Count: one two three", model=MODEL))
        passed &= _result("stream", bool(chunks), repr("".join(chunks)[:80]))
    except Exception as e:  # noqa: BLE001
        passed &= _result("stream", False, repr(e))

    # 4. bad key -> should error (401)
    try:
        bad = OrcaRouterConnection("orcarouter-bad", api_key="sk-orca-invalid-key")
        bad.chat("hi", model=MODEL)
        passed &= _result("bad key raises", False, "no error raised")
    except Exception as e:  # noqa: BLE001
        passed &= _result("bad key raises", True, type(e).__name__)

    # 5. bad model -> should error
    try:
        conn.chat("hi", model="does-not-exist/nope-9")
        passed &= _result("bad model raises", False, "no error raised")
    except Exception as e:  # noqa: BLE001
        passed &= _result("bad model raises", True, type(e).__name__)

    print("\n" + ("ALL PASSED" if passed else "SOME FAILED"))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
