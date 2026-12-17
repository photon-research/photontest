"""Stage B of the hidden-mismatch program: the Rust core's numbers equal the Python engine's by ==.

Each case pins one arithmetic order or dtype the Python reference uses (file:line in the comments):
- float32 intermediates: a window's formula source and a cross-sectional #Sum/#Avg input are NumPy float32
  arithmetic of float32 prices (library._rewrite_post_process_ast -> _eval_full_matrix; _eval_cross_sectional_2d);
- Bottleneck order: rt_ma and the prepared MA / Sum are move_mean / move_sum (indicators_v2.sma_2d, roll_sum_2d),
  phased on the dense grid row; CCI's mean deviation is a row-order loop (_mean_abs_dev_2d_numba); PercentRank is
  100 / (n - 1) * k (_percentrank_kernel);
- the IndicatorCacheV2 dollar MA multiplies C * V in float32;
- a static slippage FlatExpr runs in float64 at the fill (compiler._flatten_static_or_lookup).
"""
import numpy as np
import pytest

from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results
from photontest.engine.rust.evalcheck import check_expressions
from tests.test_rust_core_evalcheck import panel
from tests.test_rust_core_same_clock_data import gappy_panel

pytest.importorskip("photon_rust_core")

OFF = {"data_validation_mode": "off", "time_index_guard": "off"}
AVAILABILITY = [{}, {"use_available_bars": False}, {"rt_library_use_available_bars": False}]

WINDOWS = [
    # D: Bottleneck move_mean order
    "rt_ma(C,3)", "rt_ma(V,3)", "rt_ma(V,min(BarNum,3))", "MA(C,7)", "MA(V,5)",
    # A / B: float32 sources
    "rt_ma(C/V,3)", "rt_ma(V*C,6)", "rt_percentrankn(40, V-C, 7)", "MA(V*C,9)", "Sum(C-O,4)",
    "rt_ma((H+L)/2,3)", "ma_dollar_5_avail", "ma_dollar_1_avail",
    # E and PercentRank order
    "CCI(3)", "CCI(14)", "PercentRank(C,3)", "PercentRank(C-O,6)",
]


def _exact(texts, frame, timeframe, **options):
    frame.attrs.update(timeframe=timeframe, bar_label="start")
    reports = check_expressions(texts, frame, options={**OFF, **options}, base_timeframe=timeframe, exact=True)
    assert all(r.passed for r in reports.values()), {k: v for k, v in reports.items() if not v.passed}


@pytest.mark.parametrize("availability", AVAILABILITY)
@pytest.mark.parametrize("timeframe", ["1d", "1h"])
def test_base_clock_windows_are_bit_exact(timeframe, availability):
    _exact(WINDOWS, panel(timeframe, rows=400), timeframe, **availability)


@pytest.mark.parametrize("availability", AVAILABILITY)
def test_daily_producer_windows_are_bit_exact(availability):
    # the daily producer's prepared MA is sma_2d also for a strict Library MA; CCI and rt_ma as on the base clock
    _exact(["Extern(~Daily,MA(C,3))", "Extern(~Daily,MA(C,5)[1])", "Extern(~Daily,CCI(3))",
            "Extern(~Daily,rt_ma(V,3))"], panel("1h", rows=600), "1h", **availability)


@pytest.mark.parametrize("timeframe", ["1d", "1h"])
def test_cross_sums_of_float32_values_are_bit_exact(timeframe):
    # np.nansum / np.nanmean of a float32 matrix add in float32 (panel.rs sum_avg)
    _exact(["#Sum(C)", "#Avg(V*C)", "MA(#Avg(C),3)", "#Avg((C-O)/C)", "#Sum(C,C>31)", "#Sum(#Rank(C))"],
           gappy_panel(timeframe, rows=120), timeframe)


def _wide_panel(timeframe, symbols=40, rows=200):
    """Enough symbols for NumPy's pairwise row sum (8 lanes from 8 values) to differ from a sequential one."""
    import pandas as pd

    rng = np.random.default_rng(3)
    dates = pd.date_range("2024-01-01", periods=rows, freq="h" if timeframe == "1h" else "D")
    frames = []
    for i in range(symbols):
        c = 50 * np.exp(np.cumsum(rng.normal(0, .02, rows)))
        frame = pd.DataFrame({"date": dates, "symbol": f"S{i:03d}", "O": c * (1 + rng.normal(0, .005, rows)),
                              "H": c * 1.02, "L": c * .98, "C": c, "V": rng.integers(1000, 9000, rows).astype(float)})
        frames.append(frame.drop(index=rng.choice(rows, 5, replace=False)))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def test_cross_aggregates_sum_symbol_rows_pairwise():
    # _eval_cross_sectional_2d's nansum / nanmean / nanstd over a C-order row: NumPy's pairwise sum, missing as 0
    _exact(["#Avg(C)", "#Sum(V*C)", "#Avg(ATR(30)/MA(C,30))", "#Avg(C/C[1])", "#Std(C/C[1])", "#Avg(MA(C,5))"],
           _wide_panel("1d"), "1d")
    _exact(["Extern(~Daily,#Avg(ATR(30)/MA(C,30)))", "Extern(~Daily,#Std(C/C[1]))", "Extern(~Daily,#Sum(C))"],
           _wide_panel("1h", rows=300), "1h")


@pytest.mark.parametrize("slippage", ["O * O / O * 0.001", "Max(O * O / O, O[1]) * 0.001", "Sqrt(O * O / O) * 0.001"])
def test_static_slippage_is_bit_exact(slippage):
    from tests.test_rust_core_gap_followup_a import RT, _limit, _near_tie_frame

    strategies = _limit("C * 0.9 + C * 0.1", slippage=slippage)
    reference = run_backtest(strategies, _near_tie_frame(), 100_000, dict(RT))
    candidate = run_backtest(strategies, _near_tie_frame(), 100_000, {**RT, "core": "rust"})
    rows = candidate if isinstance(candidate, list) else [candidate]
    assert all(row.get("core_path") == "rust" for row in rows), [row.get("core_fallback") for row in rows]
    report = compare_results(reference, candidate, kind="case", exact=True)
    assert report.passed, report.text()


def test_a_comparison_in_a_flat_slippage_runs_on_python():
    # FlatExpr rounds float32 matrix arithmetic inside a comparison (compiler.flatten_expr): not reproduced
    from tests.test_rust_core_gap_followup_a import RT, _limit, _near_tie_frame

    strategies = _limit("C * 0.9 + C * 0.1", slippage="If(O > O[1], O * O / O, O) * 0.001")
    row = run_backtest(strategies, _near_tie_frame(), 100_000, {**RT, "core": "rust"})
    row = row[0] if isinstance(row, list) else row
    assert row["core_path"] == "python"
    assert "a comparison in a FlatExpr slippage formula" in row["core_fallback"]["reason"]


def test_float32_sum_order_differs_from_float64():
    """The cross-sectional float32 sum is not the float64 sum rounded once (why sum32 exists)."""
    values = np.array([16777216.0, 1.0, 1.0], dtype=np.float32)
    assert float(np.nansum(values)) != float(np.float32(np.sum(values.astype(np.float64))))
