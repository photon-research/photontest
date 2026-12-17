"""B7 size calibration: set each unit's size Parameter so its stand-alone volatility hits a target."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.realtest_execution import run_rts
from photontest.research.size_calibration import calibrate_sizes
from photontest.rts_variants import run_script

PYTHON_LOOP = {"core": "python", "bar_core": "off"}


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    folder = tmp_path_factory.mktemp("sizes")
    dates = pd.bdate_range("2023-01-02", "2024-06-28")
    rng = np.random.default_rng(3)
    rows = []
    for k in range(6):
        close = 50 * (k + 1) * np.exp(np.cumsum(rng.normal(0.0003, 0.015, len(dates))))
        opens = close * (1 + rng.normal(0, 0.004, len(dates)))
        rows += [(d.strftime("%Y-%m-%d"), f"S{k}", o, max(o, c) * 1.01, min(o, c) * 0.99, c, 1e6)
                 for d, o, c in zip(dates, opens, close)]
    pd.DataFrame(rows, columns=["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]).to_csv(
        folder / "bars.csv", index=False)
    script = folder / "book.rts"
    script.write_text("""Settings:
    AccountSize: 100000

Parameters:
    SizeDip: 10
    SizeTrend: 20
    SizeCap: 10
    SizeBook: 100
    SizeNever: 10

Strategy: Dip
    Side: Long
    EntrySetup: C < MA(C, 10) * 0.98
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: SizeDip
    MaxPositions: 3

Strategy: Trend
    Side: Long
    EntrySetup: C > MA(C, 20)
    ExitRule: C < MA(C, 20)
    QtyType: Percent
    Quantity: SizeTrend
    MaxPositions: 2

Strategy: Capped
    Side: Long
    EntrySetup: C < MA(C, 10) * 0.98
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: SizeCap
    MaxPositions: 3
    MaxExposure: 60

Strategy: Never
    Side: Long
    EntrySetup: 0
    QtyType: Percent
    Quantity: SizeNever

StatsGroup: Book
    Using: Dip, Trend
    Budget: SizeBook
""")
    return script, str(folder / "bars.csv")


def _vol(script, data, unit_members, params, start=None, end=None):
    result = run_script(script, params=params, keep=unit_members, data=data, engine_options=PYTHON_LOOP)
    row = next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0])
    equity = pd.Series(row["equity_curve"], index=pd.to_datetime(row.get("daily_dates", row["bar_dates"])))
    return float(equity.pct_change().loc[start:end].dropna().std() * np.sqrt(252) * 100)


def test_linear_sleeve_one_pass(book):
    script, data = book
    out = calibrate_sizes(script, {"Dip": 5.0}, size_params={"Dip": "SizeDip"}, start="2023-03-01",
                          end="2024-03-29", iterations=1, data=data, engine_options=PYTHON_LOOP)
    assert set(out) == {"params", "achieved_vol"}
    size = out["params"]["SizeDip"]
    assert size != 10 and round(size, 1) == size
    assert abs(out["achieved_vol"]["Dip"] - 5.0) < 0.05
    # The reported volatility is the final re-measured run at the returned (rounded) size.
    assert out["achieved_vol"]["Dip"] == pytest.approx(
        _vol(script, data, ["Dip"], {"SizeDip": size}, "2023-03-01", "2024-03-29"), rel=1e-12)


def test_capped_sleeve_converges_by_iteration_2(book):
    script, data = book
    kwargs = dict(size_params={"Capped": "SizeCap"}, data=data, engine_options=PYTHON_LOOP)
    one = calibrate_sizes(script, {"Capped": 8.0}, iterations=1, **kwargs)
    two = calibrate_sizes(script, {"Capped": 8.0}, iterations=2, **kwargs)
    miss_one = abs(one["achieved_vol"]["Capped"] - 8.0)
    miss_two = abs(two["achieved_vol"]["Capped"] - 8.0)
    assert miss_one > 0.1  # the exposure cap makes volatility non-linear in size
    assert miss_two < 0.1 and miss_two < miss_one


def test_budget_parameter_as_size(book, tmp_path):
    script, data = book
    out_path = tmp_path / "calibrated.rts"
    out = calibrate_sizes(script, {"Book": 6.0}, size_params={"Book": "SizeBook"}, iterations=1,
                          out_path=out_path, data=data, engine_options=PYTHON_LOOP)
    size = out["params"]["SizeBook"]
    assert size != 100
    assert abs(out["achieved_vol"]["Book"] - 6.0) < 0.05
    text = out_path.read_text()
    assert f"SizeBook: {size:g}" in text
    # The written script is the whole book at the calibrated sizes.
    written = run_rts(script, source_text=text, data=data, engine_options=PYTHON_LOOP)
    direct = run_script(script, params={"SizeBook": size}, data=data, engine_options=PYTHON_LOOP)
    assert [r["trades"] for r in written.results] == [r["trades"] for r in direct.results]
    assert {r["strategy_name"] for r in written.results} >= {"Dip", "Trend", "Capped"}


def test_unknown_names_raise(book):
    script, data = book
    with pytest.raises(KeyError, match="Nope"):
        calibrate_sizes(script, {"Nope": 5.0}, size_params={"Nope": "SizeDip"}, data=data)
    with pytest.raises(KeyError, match="Nope"):
        calibrate_sizes(script, {"Dip": 5.0}, size_params={"Dip": "Nope"}, data=data)
    with pytest.raises(ValueError, match="size parameter"):
        calibrate_sizes(script, {"Dip": 5.0}, size_params={}, data=data)
    with pytest.raises(ValueError, match="target"):
        calibrate_sizes(script, {"Dip": 0.0}, size_params={"Dip": "SizeDip"}, data=data)
    with pytest.raises(ValueError, match="share"):
        calibrate_sizes(script, {"Dip": 5.0, "Trend": 5.0}, size_params={"Dip": "SizeDip", "Trend": "SizeDip"},
                        data=data)


def test_zero_volatility_rejected(book):
    script, data = book
    with pytest.raises(ValueError, match="zero"):
        calibrate_sizes(script, {"Never": 5.0}, size_params={"Never": "SizeNever"}, data=data,
                        engine_options=PYTHON_LOOP)
