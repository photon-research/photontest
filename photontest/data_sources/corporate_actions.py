"""P4-B5: corporate-action import — validation + canonicalization + PIT matrix builder.

Pure data logic (no engine edits, no external fetch here — the fetch is a thin follow-on that just
needs to produce the raw frame this module validates). Turns a raw splits/dividends table into a
canonical, de-duplicated, PIT-sorted frame, and builds the (date, symbol) split-ratio / dividend
matrices the engine consumes — with NO double-count (split ratios MULTIPLY, dividends SUM per
(date,symbol), each only where an action actually occurred).

Canonical schema: columns date, symbol, action_type ("split" | "dividend"), value
(split ratio > 0 for a split; cash dividend >= 0 for a dividend).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

_VALID_TYPES = {"split", "dividend"}


@dataclass
class CorpActionReport:
    n_in: int
    n_out: int
    n_dropped: int
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"n_in": self.n_in, "n_out": self.n_out, "n_dropped": self.n_dropped,
                "warnings": list(self.warnings)}


def normalize_corporate_actions(df: pd.DataFrame) -> tuple[pd.DataFrame, CorpActionReport]:
    """Validate + canonicalize a raw corporate-action table. Drops rows with missing fields, an
    unknown action_type, a non-positive split ratio, or a negative dividend; de-duplicates exact
    (date,symbol,action_type,value) repeats; returns a date/symbol-sorted canonical frame + a report.
    Never raises on bad rows (they're dropped + reported)."""
    cols = {"date", "symbol", "action_type", "value"}
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["date", "symbol", "action_type", "value"]), CorpActionReport(0, 0, 0)
    missing = cols - set(df.columns)
    if missing:
        raise ValueError(f"corporate actions missing required columns: {sorted(missing)}")
    n_in = len(df)
    warnings: list[str] = []
    work = df[["date", "symbol", "action_type", "value"]].copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["action_type"] = work["action_type"].astype(str).str.strip().str.lower()
    work["symbol"] = work["symbol"].astype(str)
    work["value"] = pd.to_numeric(work["value"], errors="coerce")

    bad_date = work["date"].isna()
    bad_type = ~work["action_type"].isin(_VALID_TYPES)
    bad_value = work["value"].isna()
    bad_split = (work["action_type"] == "split") & (work["value"] <= 0.0)
    bad_div = (work["action_type"] == "dividend") & (work["value"] < 0.0)
    drop_mask = bad_date | bad_type | bad_value | bad_split | bad_div
    if int(bad_split.sum()):
        warnings.append(f"dropped {int(bad_split.sum())} split rows with ratio <= 0")
    if int(bad_div.sum()):
        warnings.append(f"dropped {int(bad_div.sum())} dividend rows with amount < 0")
    if int((bad_date | bad_type | bad_value).sum()):
        warnings.append(f"dropped {int((bad_date | bad_type | bad_value).sum())} rows with missing/invalid fields")

    clean = work[~drop_mask].drop_duplicates(subset=["date", "symbol", "action_type", "value"])
    clean = clean.sort_values(["date", "symbol", "action_type"]).reset_index(drop=True)
    return clean, CorpActionReport(n_in=n_in, n_out=len(clean), n_dropped=n_in - len(clean), warnings=warnings)


def build_action_matrices(clean_df: pd.DataFrame, dates, symbols) -> dict:
    """Build PIT (len(dates) x len(symbols)) matrices from a canonical corp-action frame:
      - 'split_ratio': default 1.0 (no split); multiple same-day splits MULTIPLY.
      - 'dividend':    default 0.0; multiple same-day dividends SUM.
    Each action lands on the first bar of its New York session, so intraday and timezone-aware
    grids keep it. Actions outside the grid's date span or symbols are ignored; an action inside
    the span with no bar that session is skipped with a warning. No double-count."""
    from .events import ny_session_dates

    symbols = list(symbols)
    session = ny_session_dates(list(dates))
    d, n = len(session), len(symbols)
    split = np.ones((d, n), dtype=np.float64)
    div = np.zeros((d, n), dtype=np.float64)
    first_bar: dict = {}
    for i, day in enumerate(session):
        first_bar.setdefault(day, i)
    sym_to_col = {s: j for j, s in enumerate(symbols)}
    missed = 0
    for _, r in (clean_df if clean_df is not None else pd.DataFrame()).iterrows():
        j = sym_to_col.get(str(r["symbol"]))
        if j is None or d == 0:
            continue
        day = ny_session_dates([r["date"]])[0]
        i = first_bar.get(day)
        if i is None:
            missed += int(session[0] <= day <= session[-1])
            continue
        if r["action_type"] == "split":
            split[i, j] *= float(r["value"])
        elif r["action_type"] == "dividend":
            div[i, j] += float(r["value"])
    if missed:
        warnings.warn(
            f"{missed} corporate action(s) fall on a session with no bar and were not applied",
            UserWarning,
            stacklevel=2,
        )
    return {"split_ratio": split, "dividend": div}
