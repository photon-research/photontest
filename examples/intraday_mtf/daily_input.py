"""A minute book that reads official daily bars beside its minute bars (``tf_data: {"1d": frame}``).

The entry filter is a z-score of the daily true range over 100 sessions: ``Daily(...)`` reads the supplied daily
rows (their own history before the first minute bar counts), so the filter is ready on the first minute session.
Built from the minutes alone it would need 100 sessions of minute bars. The Rust core and the Python engine give the
same trades. Synthetic data; a mechanics example, not a recommended strategy.

Live and paper (PhotonLive Pro) take the same input as a file your data job writes:
``portfolio_options.tf_data: {"1d": {"data_source": "/absolute/path/daily.parquet"}}``; each event reads it.
Guide: docs/reference/MIXED_TIMEFRAME_BACKTESTS.md, "A daily input beside minute bars".

Run: ``python -m examples.intraday_mtf.daily_input``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt

SYMBOLS = ("AAA", "BBB")


def minute_bars(days: pd.DatetimeIndex, seed: int = 3) -> pd.DataFrame:
    """390 one-minute bars a session, 09:30 to 15:59 (naive New York times)."""
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in SYMBOLS:
        price, rows = 100.0, []
        for day in days:
            index = pd.date_range(f"{day.date()} 09:30", periods=390, freq="1min")
            close = price * np.exp(np.cumsum(rng.normal(0.0, 0.0008, 390)))
            open_ = np.r_[price, close[:-1]]
            price = close[-1]
            rows.append(pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.0002,
                                      "L": np.minimum(open_, close) * 0.9998, "C": close, "V": 1000.0}, index=index))
        frame = pd.concat(rows)
        frame.index = pd.MultiIndex.from_arrays([frame.index, [symbol] * len(frame)], names=["date", "symbol"])
        parts.append(frame)
    return pd.concat(parts).sort_index()


def daily_bars(minutes: pd.DataFrame, history: int = 120, seed: int = 11) -> pd.DataFrame:
    """The official daily bars: ``history`` earlier days, then the minutes' days (with a wider auction high on every
    other day, which the minute bars miss)."""
    stamps = minutes.index.get_level_values(0).normalize()
    grouped = minutes.groupby([stamps, minutes.index.get_level_values(1)])
    recent = pd.DataFrame({"O": grouped.O.first(), "H": grouped.H.max(), "L": grouped.L.min(), "C": grouped.C.last(),
                           "V": grouped.V.sum()})
    recent.index.names = ["date", "symbol"]
    recent["H"] += np.arange(len(recent)) % 2 * 3.0
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=stamps.min() - pd.offsets.BDay(1), periods=history)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, (history, len(SYMBOLS))), axis=0))
    spread = rng.uniform(0.5, 4.0, (history, len(SYMBOLS)))
    earlier = pd.DataFrame({"O": close.ravel(), "H": (close + spread).ravel(), "L": (close - spread / 2).ravel(),
                            "C": close.ravel(), "V": 1e6},
                           index=pd.MultiIndex.from_product([dates, SYMBOLS], names=["date", "symbol"]))
    daily = pd.concat([earlier, recent]).sort_index()
    daily.attrs.update(timeframe="1d")
    return daily


STRATEGY = pt.AdvancedStrategy(
    name="RangeZ", side="long", max_positions=2, qty_type="percent", quantity=0.4,
    entry_setup="BarTime == 1000 and Daily((ATR(1) - MA(ATR(1), 100)) / StdDev(ATR(1), 100)) > -0.5",
    exit_rule="bars_held >= 30")


def run(core: str = "rust_only") -> dict:
    minutes = minute_bars(pd.bdate_range("2024-03-04", periods=8))
    result = pt.run_backtest(STRATEGY, minutes, initial_capital=100_000, options={
        "core": core, "timeframe": "1m", "tf_data": {"1d": daily_bars(minutes)}})
    return result if isinstance(result, dict) else result[0]


if __name__ == "__main__":
    rust, python = run("rust_only"), run("python")
    print(f"core {rust['core_path']}: {len(rust['trades'])} trades, final equity {rust['final_equity']:,.2f}")
    print(f"python engine: {len(python['trades'])} trades, final equity {python['final_equity']:,.2f}")
