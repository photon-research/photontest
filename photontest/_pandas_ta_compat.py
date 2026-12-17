from __future__ import annotations

from types import ModuleType


def load_pandas_ta() -> ModuleType:
    """Return the canonical Tier-4 technical-analysis module: ``pandas_ta_classic``.

    PhotonTest standardizes on ``pandas-ta-classic`` (module ``pandas_ta_classic``),
    the actively-maintained, numpy-2-compatible successor to the original
    ``pandas_ta``. The original package is unmaintained (numpy-2 import breakage
    unfixed on PyPI) and is intentionally NOT used as a fallback — depending on it
    would reintroduce the fragility the fork exists to fix.

    This is the single source of truth for the TA module across the codebase
    (``ta_namespace`` and ``indicators_v2``). The one indicator the classic
    fork lacks — Connors RSI — is implemented natively in
    ``indicators_v2.crsi_2d``.
    """
    try:
        import pandas_ta_classic as pta
    except ImportError as exc:
        raise ImportError(
            "pandas-ta-classic is required for Tier-4 / ta.* technical indicators. "
            "Install it with `pip install pandas-ta-classic` (declared in pyproject)."
        ) from exc
    return pta
