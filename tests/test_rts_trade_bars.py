import numpy as np
import pandas as pd

from photontest.realtest_execution import _RtsTradeBars


def test_trade_bars_read_like_a_reindexed_symbol_slice():
    days = pd.date_range("2024-01-01", periods=8, freq="h")
    rows = [(day, symbol) for i, day in enumerate(days) for symbol in ("AAA", "BBB", "CCC")
            if not (symbol == "BBB" and i in {0, 3, 4}) and not (symbol == "AAA" and i == 7)]
    index = pd.MultiIndex.from_tuples(rows, names=["date", "symbol"])
    frame = pd.DataFrame({"O": np.arange(len(rows)) + 0.5, "H": np.arange(len(rows)) + 1.5}, index=index)
    frame.loc[(days[2], "AAA"), "H"] = np.nan
    window = frame.loc[frame.index.get_level_values("date") >= days[1]]  # unused levels stay in the index
    dates = days[1:]
    bars = _RtsTradeBars(window, dates, {"AAA", "BBB"})
    for symbol in ("AAA", "BBB"):
        old = window.xs(symbol, level="symbol").reindex(dates)
        for field in "OH":
            for row in range(len(dates)):
                np.testing.assert_equal(bars.at(field, symbol, row), float(old[field].iloc[row]))
                for last in range(row, len(dates) + 1):
                    span = bars.span(field, symbol, row, last)
                    np.testing.assert_array_equal(span[~np.isnan(span)], old[field].iloc[row:last].dropna().to_numpy())
