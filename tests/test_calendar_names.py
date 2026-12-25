"""Year and Month are DateYear and DateMonth wherever a formula is read: on the test's bars and on a strategy's own clock."""
import numpy as np
import pandas as pd
import pytest

import photontest as pt

DAYS = pd.bdate_range("2023-11-01", periods=60)
HOURS = pd.DatetimeIndex([day + pd.Timedelta(hours=hour) for day in DAYS for hour in range(10, 17)])


def trades(setup, clock, **columns):
    close = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.003, len(HOURS))))
    data = pd.DataFrame({"O": close, "H": close * 1.002, "L": close * 0.998, "C": close, "V": 1e6, **columns},
                        index=pd.MultiIndex.from_product([HOURS, ["AAA"]], names=["date", "symbol"]))
    data.attrs["timeframe"] = "1h"
    strategy = dict(name="S", side="long", entry_setup=setup, exit_rule="bars_held >= 2", qty_type="percent", quantity=0.5, decision_timeframe=clock)
    result = pt.run_backtest([strategy], data, options={"core": "python", "bar_core": "off", "bar_label": "end"})
    return [str(entry)[:16] for entry in pt.trades_frame(result)["entry_date"]]


@pytest.mark.parametrize("clock", ["1d", "1h", "4h", None])
@pytest.mark.parametrize("short, long", [("Year == 2024", "DateYear == 2024"), ("Month == 12", "DateMonth == 12")])
def test_the_short_name_reads_as_the_long_one(short, long, clock):
    assert trades(short, clock) == trades(long, clock) != []


def test_a_data_column_of_that_name_wins():
    assert trades("Year > 0", "1d", Year=np.where(HOURS.month == 1, 1.0, -1.0)) == trades("DateMonth == 1", "1d")
