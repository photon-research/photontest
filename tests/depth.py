"""Grid size for the seed-swept engine tests.

Every run uses the first seed of each grid (2026-11-26: small, fast tests; a second seed cost about a quarter of the
nightly grids); the deep lane (`tools/test_lane.py deep`, before a release) sets PHOTONTEST_DEEP_TESTS=1 and runs the
whole grid. A named environment variable still overrides one grid.
"""

from __future__ import annotations

import os

DEEP = os.environ.get("PHOTONTEST_DEEP_TESTS") == "1"
QUICK_SEEDS = 1


def seeds(deep: int, name: str | None = None) -> range:
    """Seeds 0..n-1: `deep` of them in the deep lane, at most QUICK_SEEDS otherwise."""
    default = deep if DEEP else min(deep, QUICK_SEEDS)
    return range(int(os.environ.get(name, default)) if name else default)
