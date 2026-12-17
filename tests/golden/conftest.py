"""Golden-fixture helpers for engine-consolidation parity anchors.

A golden fixture is a committed JSON snapshot of a V3 run result asserted to
match a value previously produced by the engine the anchor is replacing.
Regenerate intentionally with PHOTONTEST_REGEN_GOLDEN=1; never auto-overwrite.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"


def load_or_regen(name: str, produced: dict[str, Any]) -> dict[str, Any]:
    """Return the committed golden for `name`, writing it if regen is requested.

    When PHOTONTEST_REGEN_GOLDEN=1 the freshly `produced` dict is written and
    returned (intentional re-baseline). Otherwise the committed file is loaded;
    a missing file is a hard error (golden must be committed, not synthesized).
    """
    path = FIXTURE_DIR / f"{name}.json"
    if os.getenv("PHOTONTEST_REGEN_GOLDEN") == "1":
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(produced, indent=2, sort_keys=True) + "\n")
        return produced
    assert path.exists(), f"Golden fixture missing: {path} (regen with PHOTONTEST_REGEN_GOLDEN=1)"
    return json.loads(path.read_text())
