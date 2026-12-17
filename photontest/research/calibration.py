"""P2-D6: cost-calibration loop (recon-neutral; proposes cost params from live fills).

Fits a slippage parameter from observed fills (executed vs reference price) so the backtest's cost
model can be calibrated to live reality. Output is a PROPOSAL for human approval — this module never
mutates engine config or applies anything. Pure stats; no engine calls.

Realized slippage cost (bps), sign-aware so an adverse fill is POSITIVE for both sides:
    cost_bps = side_sign * (executed - reference) / reference * 1e4
where side_sign = +1 for a buy/long (paying above reference is adverse) and -1 for a sell/short
(receiving below reference is adverse). Positive => the fill cost the strategy money vs reference.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np


def _side_sign(side: Any) -> Optional[float]:
    s = str(side).strip().lower()
    if s in {"buy", "long", "b", "1", "+1"}:
        return 1.0
    if s in {"sell", "short", "s", "-1"}:
        return -1.0
    try:
        v = float(side)
        if v > 0:
            return 1.0
        if v < 0:
            return -1.0
    except (TypeError, ValueError):
        pass
    return None


def realized_slippage_bps(executed_price: float, reference_price: float, side: Any) -> Optional[float]:
    """Sign-aware realized slippage in bps (positive = adverse), or None if inputs are unusable."""
    sign = _side_sign(side)
    try:
        ex = float(executed_price)
        ref = float(reference_price)
    except (TypeError, ValueError):
        return None
    if sign is None or not np.isfinite(ex) or not np.isfinite(ref) or ref == 0.0:
        return None
    return sign * (ex - ref) / ref * 1e4


@dataclass
class SlippageCalibration:
    n_fills: int
    mean_bps: Optional[float]
    median_bps: Optional[float]
    std_bps: Optional[float]
    p90_bps: Optional[float]
    proposed_slippage_bps: Optional[float]  # robust point estimate (median, clamped >= 0)
    status: str                              # "ok" | "insufficient_data"

    def to_dict(self) -> dict:
        return {
            "n_fills": self.n_fills, "mean_bps": self.mean_bps, "median_bps": self.median_bps,
            "std_bps": self.std_bps, "p90_bps": self.p90_bps,
            "proposed_slippage_bps": self.proposed_slippage_bps, "status": self.status,
        }


def calibrate_slippage(fills: Iterable[dict], *, min_fills: int = 10,
                       executed_key: str = "executed_price", reference_key: str = "reference_price",
                       side_key: str = "side") -> SlippageCalibration:
    """Fit a slippage proposal from an iterable of fill dicts (each with executed/reference price +
    side). The proposed slippage_bps is the MEDIAN realized cost (robust to outliers), clamped to
    >= 0 (a cost model can't be negative). status='insufficient_data' below min_fills usable rows.
    Never raises; unusable rows are skipped."""
    vals: list[float] = []
    for f in fills or []:
        try:
            v = realized_slippage_bps(f.get(executed_key), f.get(reference_key), f.get(side_key))
        except AttributeError:
            v = None
        if v is not None and np.isfinite(v):
            vals.append(v)
    n = len(vals)
    if n < int(min_fills):
        return SlippageCalibration(n, None, None, None, None, None, "insufficient_data")
    arr = np.asarray(vals, dtype=np.float64)
    median = float(np.median(arr))
    return SlippageCalibration(
        n_fills=n,
        mean_bps=float(np.mean(arr)),
        median_bps=median,
        std_bps=float(np.std(arr, ddof=1)) if n >= 2 else 0.0,
        p90_bps=float(np.percentile(arr, 90)),
        proposed_slippage_bps=float(max(0.0, median)),  # robust + non-negative (cost)
        status="ok",
    )


def calibrate_slippage_from_dataframe(df, **kwargs) -> SlippageCalibration:
    """Convenience wrapper: calibrate from a DataFrame with executed/reference/side columns."""
    if df is None or getattr(df, "empty", True):
        return SlippageCalibration(0, None, None, None, None, None, "insufficient_data")
    return calibrate_slippage((row._asdict() if hasattr(row, "_asdict") else dict(row)
                               for row in df.to_dict("records")), **kwargs)
