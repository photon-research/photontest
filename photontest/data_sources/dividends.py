"""B15: cash dividends per share from price series, for the ``dividend`` data column.

Builds the ``dividend`` column a ``Settings: Dividends: True`` script (or the engine option
``corporate_action_policy="separate_actions"``) pays as cash on each ex-date: a long receives
shares x dividend, a short pays it. Pure data logic, no fetch.

Prices on a ``(date, symbol)`` index:

- ``split_close``: closes adjusted for splits only (the backtest prices).
- ``total_return_close``: closes adjusted for splits and dividends.

Same vendor (no raw closes given): g = total_return / split. On an ex-date g steps down by the
dividend factor, so the yield is ``1 - g[t-1] / g[t]``.

Two vendors (pass both raw closes): ``raw_close`` is the unadjusted close of the split vendor and
``tr_raw_close`` the unadjusted close of the total-return vendor. f = total_return / tr_raw holds
that vendor's split and dividend factor, k = raw / split the split vendor's split factor; the
yield is ``1 - (f[t-1] / f[t]) * (k[t-1] / k[t])``, so a split cancels out. A day counts only
where the two raw closes agree within 1% on both days (this guards against ticker reuse).

Steps within adjusted-close rounding noise (``1e-4 + 2e-4 / total_return_close[t-1]``) are no
event. Cash per split-adjusted share = yield x ``split_close[t-1]``: it uses only the prior close
and the adjustment step, never the ex-date close.

Only yields in (0, ``special_above``] are trusted. A larger step (special dividend, spin-off,
vendor mismatch) or a step the wrong way is unresolved: its ``dividend`` is 0 and
``dividend_known`` is False until the caller gives the amount in ``explicit_amounts``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

VENDOR_MATCH = 0.01


def dividend_cash(split_close: pd.Series, total_return_close: pd.Series, *,
                  raw_close: pd.Series | None = None, tr_raw_close: pd.Series | None = None,
                  special_above: float = 0.10,
                  explicit_amounts: pd.Series | None = None) -> pd.DataFrame:
    """Ex-date dividend cash per split-adjusted share on the ``split_close`` index.

    Columns:
    - ``dividend``: cash per split-adjusted share on the ex-date, 0 elsewhere and on unresolved
      events. ``explicit_amounts`` (same units, on ``(date, symbol)``) replace it where given.
    - ``dividend_yield``: the reconstructed ex-date yield (also shown for unresolved events), 0 on
      days without an event, NaN where the inputs cannot tell.
    - ``dividend_known``: True where the day's cash is known: both days' prices are present (and
      the vendors agree), and the step is not unresolved. An explicit amount makes it True.
    """
    if (raw_close is None) != (tr_raw_close is None):
        raise ValueError("pass both raw_close and tr_raw_close (two vendors) or neither (same vendor)")
    if not isinstance(split_close.index, pd.MultiIndex) or split_close.index.nlevels != 2:
        raise ValueError("prices need a (date, symbol) MultiIndex")
    index = split_close.index
    symbol_level = index.names[1] if index.names[1] is not None else 1

    def aligned(series):
        return pd.to_numeric(series.reindex(index), errors="coerce").astype(float)

    def previous(series):
        return series.groupby(level=symbol_level, sort=False).shift(1)

    split = aligned(split_close)
    total_return = aligned(total_return_close)
    if raw_close is None:
        g = total_return / split
        ratio = previous(g) / g
        inputs_known = ratio.notna() & np.isfinite(ratio)
    else:
        raw, tr_raw = aligned(raw_close), aligned(tr_raw_close)
        f = total_return / tr_raw
        k = raw / split
        ratio = (previous(f) / f) * (previous(k) / k)
        match = ((tr_raw / raw - 1).abs() < VENDOR_MATCH)
        inputs_known = np.isfinite(ratio) & match & (previous(match.astype(float)) == 1.0)
    split_prev = previous(split)
    inputs_known &= np.isfinite(split_prev)
    y = 1.0 - ratio
    noise = 1e-4 + 2e-4 / previous(total_return)
    event = inputs_known & (y.abs() > noise)
    resolved = event & (y > 0) & (y <= special_above)
    dividend = (y * split_prev).where(resolved, 0.0)
    known = inputs_known & ~(event & ~resolved)
    if explicit_amounts is not None:
        explicit = aligned(explicit_amounts)
        given = explicit.notna()
        dividend = dividend.where(~given, explicit)
        known = known | given
    return pd.DataFrame({
        "dividend": dividend.astype(float),
        "dividend_yield": y.where(event, 0.0).where(inputs_known),
        "dividend_known": known.astype(bool),
    }, index=index)
