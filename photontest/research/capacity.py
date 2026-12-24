"""How large a run's own orders are beside what their symbols usually trade in a day: for ``photontest robust`` ("How much money fits?")
and the book report's capacity table."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

DAYS = 20
_MADE_UP = {"eod", "end_of_data", "data_ended"}  # the engine's own close where the prices end: no order


def order_fills(trades: Sequence[Mapping[str, Any]], bar_dates: Sequence[Any],
                fills: Sequence[Mapping[str, Any]] = (), first_bar: int = 0) -> pd.DataFrame:
    """One row per fill: ``day``, ``symbol``, ``strategy``, ``side`` (1 buy, -1 sell) and ``value``, its price times its shares or
    contracts. ``fills`` are a target strategy's, whose bars count from ``first_bar``."""
    days = pd.DatetimeIndex(pd.to_datetime(list(bar_dates))).tz_localize(None).normalize()
    rows = [(int(fill["bar_index"]) - first_bar, fill["symbol"], fill["strategy_name"], 1 if fill["signed_quantity"] > 0 else -1,
             abs(fill["signed_quantity"] * fill["execution_price"])) for fill in fills]
    for trade in trades:
        if trade.get("tracker"):
            continue
        side = 1 if trade.get("side", "long") == "long" else -1
        legs = [("entry", side), *([] if trade.get("exit_kind") in _MADE_UP else [("exit", -side)])]
        rows += [(int(trade[f"{leg}_date"]), trade["symbol"], trade.get("strategy", trade.get("strategy_name")), buys,
                  abs(float(trade["shares"]) * float(trade.get(f"{leg}_price", np.nan)))) for leg, buys in legs]
    table = pd.DataFrame(rows, columns=["bar", "symbol", "strategy", "side", "value"])
    table = table[table["bar"].between(0, len(days) - 1)]
    return table.assign(day=days[table["bar"].to_numpy(dtype=int)]).drop(columns="bar").reset_index(drop=True)


def of_usual_day(fills: pd.DataFrame, data: pd.DataFrame) -> pd.Series | None:
    """Each fill's value as a part of its symbol's usual day: the middle one of the 20 days before it, close times volume. A contract's
    point value stands on both sides, so it is left out. NaN without 10 such days; None when the data have no volume."""
    if "V" not in data.columns or not (data["V"] > 0).any():
        return None
    data = data.loc[data.index.get_level_values("symbol").isin(fills["symbol"].unique()), ["C", "V"]].astype(float)
    days = pd.DatetimeIndex(data.index.get_level_values("date")).tz_localize(None).normalize()
    money = (data["C"].abs() * data["V"]).groupby([days, data.index.get_level_values("symbol")]).sum(min_count=1).unstack()
    usual = money.loc[:, (money > 0).any()].rolling(DAYS, min_periods=DAYS // 2).median().shift(1).stack()
    with np.errstate(divide="ignore"):
        return fills["value"] / usual.reindex(pd.MultiIndex.from_frame(fills[["day", "symbol"]])).to_numpy()
