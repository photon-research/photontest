"""Docs must not advertise the retired V2 engine or omit the new driver modules."""

from __future__ import annotations

from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_engine_architecture_lists_new_driver_modules():
    txt = (DOCS / "reference" / "ENGINE_ARCHITECTURE.md").read_text(encoding="utf-8")
    for mod in (
        "driver_fill_math.py",
        "driver_accounting.py",
        "driver_runtime.py",
        "driver_selectors.py",
    ):
        assert mod in txt, f"File Map missing {mod}"


def test_no_doc_advertises_engine_v2_as_live():
    import re

    # Match the v2 ENGINE token in any quoting/row form (engine="v2", `v2`,
    # | v2 | table cells, etc.), not just the double-quoted literal.
    v2_engine = re.compile(
        r"""engine[\s'"=:|]*v2|[`'"|]\s*v2\s*[`'"|]""", re.IGNORECASE
    )
    for rel in (
        "reference/ENGINE_OPTIONS_QUICK_REF.md",
        "agent/COOKBOOK.md",
        "reference/DSL_REFERENCE.md",
    ):
        p = DOCS / rel
        assert p.exists(), f"Required engine-consistency document is missing: {p}"
        assert not v2_engine.search(
            p.read_text(encoding="utf-8")
        ), f"{rel} still advertises the retired v2 engine"
