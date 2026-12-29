"""Results after tax (Settings ``TaxRates``): one calculation after the test, read by the summary, the report page, the saved
files and PhotonDesk. It changes no trade, no size and no other number.

Each calendar year the closed trades' gains, and the interest of the account, are netted the US way in its simple form: short
gains with short losses, long with long, then one against the other; a net loss goes on into the next year. The tax leaves
the account on the last trading day of that year. A book that compounds then trades less money, so everything after it is
scaled down in proportion; one that does not compound keeps its trade sizes, and only the money is gone."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

def tax_rates(raw: Any) -> tuple[float, float]:
    """``37, 20`` or ``25``: the percent on gains held up to one year and on longer ones."""
    try:
        rates = [float(part.strip().removesuffix("%")) for part in str(raw).split(",")]
    except ValueError:
        rates = []
    if len(rates) not in (1, 2) or not all(0 <= rate <= 100 for rate in rates):
        raise ValueError("TaxRates takes one or two numbers from 0 to 100, in percent: 37, 20 (gains held up to one year, "
                         "longer ones), or 25 for all gains")
    return rates[0], rates[-1]


def _net(short: float, long: float) -> tuple[float, float]:
    """A loss of one kind against the gain of the other."""
    total = short + long
    if short * long >= 0:
        return short, long
    return (total, 0.0) if (short > 0) == (total > 0) else (0.0, total)


def _long_term(side: Any, bought: Any, sold: Any) -> bool:
    """Held for more than a year. A short sale never is, however long it stays open."""
    return str(side) == "long" and pd.Timestamp(sold) > pd.Timestamp(bought) + pd.DateOffset(years=1)


def after_tax(row: Mapping[str, Any], rates: Sequence[float],
              open_positions: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any] | None:
    """The account ``row`` of a test after tax, or None without a dated curve. ``open_positions``: what is still held at the
    end (``side``, ``bought``, ``gain``). Gains and taxes are in the money of the account after tax."""
    from photontest.metrics.basic_metrics import BasicMetrics
    from photontest.metrics.calculator import MetricsCalculator
    from photontest.metrics.trade_metrics import closed_by_test_end
    from photontest.result_helpers import trades_frame

    before = MetricsCalculator(dict(row))
    table = before.table()
    if table is None or not isinstance(table.index, pd.DatetimeIndex):
        return None
    days, first, last = table.index, table.index[0].year, table.index[-1].year
    bars = pd.to_datetime(pd.Series(list(row["bar_dates"])))
    gains = {year: [0.0, 0.0] for year in range(first, last + 1)}  # up to one year, longer
    unsold = [0.0, 0.0]
    for trade, ended in zip(trades_frame(row).to_dict("records"), closed_by_test_end(row)):
        bought, sold = trade["entry_date"], trade["exit_date"]
        gain = trade.get("pnl_incl_funding")
        gain = float(trade["pnl"] if gain is None or pd.isna(gain) else gain)
        kinds = unsold if ended else gains[min(max(sold.year, first), last)]
        kinds[_long_term(trade["side"], bought, sold)] += gain
    for position in open_positions:
        unsold[_long_term(position["side"], position["bought"], bars.iloc[-1])] += float(position["gain"])
    if len(row.get("account_interest_curve") or ()) == len(bars):  # the interest so far, bar by bar
        so_far = pd.Series(np.asarray(row["account_interest_curve"], dtype=float)).groupby(bars.dt.year).last()
        for year, interest in so_far.diff().fillna(so_far).items():
            gains[min(max(year, first), last)][0] += float(interest)

    def due(short: float, long: float) -> float:
        return (max(short, 0.0) * rates[0] + max(long, 0.0) * rates[1]) / 100

    compounded, equity = before.compounded, table["equity"].to_numpy()
    kept, carried, years = 1.0, (0.0, 0.0), []  # the part of the untaxed account that is left
    part, taken = np.ones(len(days)), np.zeros(len(days))
    for year, (short, long) in gains.items():
        rows = np.flatnonzero(days.year == year)
        part[rows] = kept
        short, long = short * kept, long * kept
        net = _net(short + carried[0], long + carried[1])
        tax = due(*net)
        sold_all = due(*_net(net[0] + unsold[0] * kept, net[1] + unsold[1] * kept)) - tax
        carried = min(net[0], 0.0), min(net[1], 0.0)
        years.append({"year": int(year), "gain_short": short, "gain_long": long, "carried_loss": abs(sum(carried)), "tax": tax})
        if len(rows) and tax:
            taken[rows[-1]] = tax
            if compounded:
                kept = max(kept - tax / equity[rows[-1]], 0.0) if equity[rows[-1]] > 0 else 0.0
    # The same row with the taxes taken, so its yearly return and worst fall are counted exactly as the normal ones.
    after_equity = equity * part - taken if compounded else equity - np.cumsum(taken)
    taxed = {key: value for key, value in before.results.items()
             if key not in ("equity_curve_percent", "percent_start", "percent_base")}
    taxed.update(is_intraday=False, equity_curve=after_equity.tolist(), final_equity=float(after_equity[-1]))
    if taxed.get("realtest_compounded") is not None:
        taxed["realtest_period_profit"] = (np.asarray(taxed["realtest_period_profit"], dtype=float) * part - taken).tolist()
        for key in ("realtest_period_allocation", "realtest_session_high"):
            if taxed.get(key) is not None:
                taxed[key] = (np.asarray(taxed[key], dtype=float) * part).tolist()
    after = MetricsCalculator(taxed, periods_per_year=before.periods_per_year)
    stats = BasicMetrics(after).calculate()

    def percent(value: float) -> float | None:
        return float(value) if math.isfinite(value) else None

    return {"rates": [float(rate) for rate in rates], "annual_return_pct": percent(stats["ROR"] * 100),
            "max_drawdown_pct": percent(abs(stats["MaxDD"])), "tax_paid": float(taken.sum()),
            "tax_if_sold": max(sold_all, 0.0), "years": years, "added": not compounded,
            "dates": [day.isoformat()[:10] for day in days], "equity": [round(value, 4) for value in after_equity.tolist()],
            "returns": [percent(round(value, 12)) for value in after.table()["return"].tolist()]}
