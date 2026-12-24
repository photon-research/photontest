"""A one-minute channel breakout with rule exits during the day and a closing-auction exit at the close.

``flatten_bars_before_close: 15`` with ``flatten_exit: "session_close"``: entries stop from 15:44 (the cutoff bar);
the channel exit sells at the next bar's open during the day; whatever is still held when the 15:44 bar closes
(15:45, the decision bar) sells in the closing auction, at the official close print in the ``close_auction``
column (the session's last bar holds it). Rust core only. Synthetic data; a mechanics example, not a recommended
strategy.

Live and paper (PhotonLive Pro): a PhotonOMS equities book with auction orders on the Rust core
(``portfolio_options.core: rust``); the closing exit goes as a MOC at the first event after the decision bar.
A protective exit stop works too (until the MOC goes); live refuses it only when sleeves share symbols.
Guide: docs/reference/ENGINE_OPTIONS_QUICK_REF.md, ``flatten_exit``.

Run: ``python -m examples.intraday.breakout_auction_close``
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt

SYMBOLS = ("AAA", "BBB")
TZ = "America/New_York"
OPTIONS = {"timeframe": "1m", "bar_label": "start", "timezone": TZ, "calendar": "XNYS",
           "flatten_bars_before_close": 15, "flatten_exit": "session_close"}


def minute_bars(days: pd.DatetimeIndex, seed: int = 7) -> pd.DataFrame:
    """390 one-minute bars a session (09:30 to 15:59 New York) and the official close print on the last bar."""
    rng = np.random.default_rng(seed)
    parts = []
    for symbol in SYMBOLS:
        price, rows = 100.0, []
        for day in days:
            index = pd.date_range(pd.Timestamp(f"{day.date()} 09:30", tz=TZ), periods=390, freq="1min")
            close = price * np.exp(np.cumsum(rng.normal(0.0, 0.0009, 390)))
            open_ = np.r_[price, close[:-1]]
            price = close[-1]
            frame = pd.DataFrame({"O": open_, "H": np.maximum(open_, close) * 1.0003,
                                  "L": np.minimum(open_, close) * 0.9997, "C": close, "V": 1000.0}, index=index)
            frame["close_auction"] = np.nan
            frame.iloc[-1, frame.columns.get_loc("close_auction")] = close[-1] * (1 + rng.normal(0.0, 0.0005))
            rows.append(frame)
        frame = pd.concat(rows)
        frame.index = pd.MultiIndex.from_arrays([frame.index, [symbol] * len(frame)], names=["date", "symbol"])
        parts.append(frame)
    return pd.concat(parts).sort_index()


STRATEGY = pt.AdvancedStrategy(
    name="Channel", side="long", max_positions=2, qty_type="percent", quantity=0.4,
    entry_setup="BarTime >= 1000 and C > Highest(H, 30)[1]", entry_time="next_open",
    exit_rule="C < Lowest(L, 30)[1]", exit_time="next_open")


def run() -> dict:
    data = minute_bars(pd.bdate_range("2024-03-04", periods=8))
    result = pt.run_backtest(STRATEGY, data, initial_capital=100_000,
                             options={"core": "rust_only", **OPTIONS})
    return result if isinstance(result, dict) else result[0]


def exit_counts(result: dict) -> dict[str, int]:
    """Rule exits (at an open during the day) and closing-auction exits (at the session's last bar)."""
    bars = pd.DatetimeIndex(result["bar_dates"])
    last = [bars[t["exit_date"]].strftime("%H:%M") == "15:59" for t in result["trades"]]
    return {"rule": last.count(False), "auction": last.count(True)}


if __name__ == "__main__":
    result = run()
    print(f"core {result['core_path']}: {len(result['trades'])} trades, exits {exit_counts(result)}, "
          f"final equity {result['final_equity']:,.2f}")
