"""P7-S: final-review findings where the Rust core ran but differed from Python (or panicked). Each case is strict:
equal to Python on the Rust core, or an exact fallback to Python (which then gives its own result or error)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

core = pytest.importorskip("photon_rust_core")
if not hasattr(core, "run_backtest"):
    pytest.skip("the installed Rust core has no engine", allow_module_level=True)

BASE = {"selector_mode": "realtest", "liquidate_on_end": True, "qty_round_step": 0}
DAILY = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", liquidate_on_end=True,
             qty_round_step=0)


def _rows(result):
    return result if isinstance(result, list) else [result]


def _strict(build, frame, options, capital=100_000.):
    reference = _rows(run_backtest(build(), frame, capital, {**options, "core": "python"}))
    candidate = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert all(row["core_path"] == "rust" for row in candidate), candidate[-1].get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()
    assert [row.get("build_warning_details", []) for row in candidate] == [
        row.get("build_warning_details", []) for row in reference]
    assert any(row["trades"] for row in reference if row.get("strategy_name") != "PORTFOLIO"), "the case must trade"
    return reference, candidate


def _fallback_reason(build, frame, options, capital=100_000.):
    rows = _rows(run_backtest(build(), frame, capital, {**options, "core": "rust"}))
    assert rows[-1]["core_path"] == "python"
    return rows[-1]["core_fallback"]["reason"]


def _strategy(**fields):
    defaults = dict(name="S", side="long", qty_type="shares", quantity=1.0, max_positions=2,
                    entry_setup="BarNum > 30", exit_rule="BarsHeld >= 3")
    return AdvancedStrategy(**{**defaults, **fields})


def _thousand_frame(days, late=0):
    """Prices near 1000 moving by about 0.01: running sums of squares lose the variance there."""
    rng = np.random.default_rng(11)
    dates = pd.date_range("2010-01-01", periods=days, freq="D")
    rows = []
    for k, symbol in enumerate(["AAA", "BBB"]):
        close = 1000 + np.cumsum(rng.normal(0, 0.01, days)) + 50 * k
        for i, (d, c) in enumerate(zip(dates, close)):
            if k == 1 and i < late:
                continue  # listed later: its first rows are NaN in Python's dense matrix
            rows.append(dict(date=d, symbol=symbol, O=c, H=c + 0.02, L=c - 0.02, C=c, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _frame(days=120, symbols=("AAA", "BBB", "CCC", "DDD")):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for k, symbol in enumerate(symbols):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005 * (k - 1), 0.02, days)))
        for i, (d, c) in enumerate(zip(dates, close)):
            rows.append(dict(date=d, symbol=symbol, O=c * 1.001, H=c * 1.01, L=c * 0.99, C=c,
                             V=1e6 + 1000 * i * (k + 1) + 7))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


# 1. The prepared StdDev is indicators_v2.stddev_2d: bottleneck move_std over the dense grid, float32 out.
@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("quantity", ["StdDev(C,5) * 100000", "StdDev(5) * 100000", "StdDev(H,20) * 100000"])
def test_prepared_stddev_is_bottleneck_move_std(quantity, available):
    _strict(lambda: [_strategy(quantity_expr=quantity)], _thousand_frame(1500), {**BASE, "use_available_bars": available},
            capital=1e9)


@pytest.mark.parametrize("available", [False, True])
def test_prepared_stddev_follows_the_dense_grid_row_of_a_late_listing(available):
    _strict(lambda: [_strategy(quantity_expr="StdDev(C,5) * 100000", max_positions=2)], _thousand_frame(400, late=37),
            {**BASE, "use_available_bars": available}, capital=1e9)


# 2. DailySetup gates on Python's session days: they follow session_boundary_time (or a declared calendar).
def _hourly_gated():
    from tests.test_rust_core_book_features import _hourly
    gated = AdvancedStrategy(name="Gated", side="long", qty_type="percent", quantity=0.05, max_positions=4,
                             entry_setup="C > C[1]", exit_rule="BarsHeld >= 3")
    gated.daily_setup = "C > MA(C, 2)"
    return _hourly(), [gated]


@pytest.mark.parametrize("boundary", ["17:00", "00:30"])
def test_daily_setup_with_a_session_boundary_off_utc_midnight_runs(boundary):
    # the gate reads Python's Daily plan of the boundary sessions
    from tests.test_rust_core_book_features import OPTIONS
    frame, strategies = _hourly_gated()
    _strict(lambda: strategies, frame, {**OPTIONS, "session_boundary_time": boundary})


def test_daily_setup_with_a_midnight_session_boundary_runs():  # control: UTC days are the session days
    from tests.test_rust_core_book_features import OPTIONS
    frame, strategies = _hourly_gated()
    _strict(lambda: strategies, frame, {**OPTIONS, "session_boundary_time": "00:00"})


# 3. Q5's grid-end extension pads the per-row columns only, never the grid (long rows == grid rows here).
def test_held_ending_extension_leaves_the_grid_alone():
    dates = pd.bdate_range("2024-01-02", periods=8)
    rows = [(d, "OLD" if i < 5 else "NEW", 100. + i, 101. + i, 99. + i, 100. + i, 1000.) for i, d in enumerate(dates)]
    frame = pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])
    reference, candidate = _strict(lambda: [AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 2",
                                                             exit_rule="False", qty_type="shares", quantity=10.)],
                                   frame, DAILY, capital=10_000.)
    assert len(candidate[-1]["equity_curve"]) == len(reference[-1]["equity_curve"]) == 8


# 4. StdDev over one bar is 0 (stddev_2d), not missing.
@pytest.mark.parametrize("library", [None, {"x": "StdDev(C,1)"}])
def test_stddev_over_one_bar_is_zero(library):
    setup = "BarNum > 15 and " + ("x >= 0" if library else "StdDev(C,1) >= 0")
    options = {**BASE, "use_available_bars": True, **({"library": library} if library else {})}
    _strict(lambda: [_strategy(entry_setup=setup, exit_rule="BarsHeld >= 5", max_positions=4)], _frame(), options)


# 5. A strict Library StdDev(source, n) is post-processed by indicators_v2._roll_std_2d in float64.
def test_strict_library_stddev_is_float64():
    _strict(lambda: [_strategy(quantity_expr="1000 / sd", entry_setup="BarNum > 15", exit_rule="BarsHeld >= 5",
                               max_positions=4)],
            _frame(), {**BASE, "library": {"sd": "StdDev(C,10)"}, "use_available_bars": False})


# 6. Formulas the Python compiler rejects: the Rust core falls back and Python raises its own error.
def _small_frame(n=12, symbols=("A", "B")):
    dates = pd.bdate_range("2024-01-02", periods=n)
    rows = []
    for k, symbol in enumerate(symbols):
        for i, d in enumerate(dates):
            c = 100. + i * (1 + k) + (3 if i % 3 == 0 else 0)
            rows.append((d, symbol, c - 0.5, c + 2., c - 2., c, 1000.))
    return pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"]).set_index(["date", "symbol"])


def _small(**fields):
    base = dict(name="S", side="long", entry_setup="BarNum % 4 == 1", exit_rule="BarsHeld >= 2", qty_type="shares",
                quantity=10.)
    return lambda: [AdvancedStrategy(**{**base, **fields})]


@pytest.mark.parametrize("fields", [
    dict(entry_setup="BarNum % 4 == 1 and BarsHeld == 0"),
    dict(quantity_expr="10 + 0 * BarsHeld"),
    dict(entry_limit="C * 0.99 + 0 * BarsHeld"),
    dict(setup_skip="BarsHeld > 5"),
    dict(max_setups="1 + 0 * BarsHeld"),
    dict(exit_qty="Shares * 0 + EntryDate * 0 + 10"),
    dict(price_round="0.01 + 0 * BarsHeld"),
])
def test_runtime_identifiers_python_rejects_are_rejected_on_rust(fields):
    with pytest.raises(ValueError, match="does not support runtime identifiers") as python:
        run_backtest(_small(**fields)(), _small_frame(), 10_000., dict(DAILY, core="python"))
    with pytest.raises(ValueError) as rust:
        run_backtest(_small(**fields)(), _small_frame(), 10_000., dict(DAILY, core="rust"))
    assert str(rust.value) == str(python.value)


@pytest.mark.parametrize("formula", ["Max(0, 2 - S.Positions)", "Max(0, IIF(aaa_dd < -0.01, 3, 1) - S.Positions)"])
def test_max_new_formula_with_this_close_entries_raises_as_on_python(formula):
    from tests.test_rust_core_book_features import _hourly, _max_new_case
    strategies, options = _max_new_case(formula)
    strategies[1].entry_time = "this_close"
    with pytest.raises(ValueError, match="MaxNewPos formula with a this_close member is not supported yet"):
        run_backtest(strategies, _hourly(), 100_000., {**options, "core": "rust"})


# 7. A PriceRound reading a position: Python's ValueError, never a Rust panic in the sub-tick scan.
@pytest.mark.parametrize("read", ["PositionShares", "EntryDate"])
def test_price_round_reading_a_position_raises_as_on_python(read):
    with pytest.raises(ValueError, match="price_round does not support runtime identifiers"):
        run_backtest(_small(price_round=f"0.01 + 0 * {read}")(), _small_frame(), 10_000., dict(DAILY, core="rust"))


# 8. NumPy negation keeps a float32 price's dtype: the float32 refusals see through a sign.
@pytest.mark.parametrize("setup, refusal", [
    ("rt_cos(-C) > 0", "function:rt_cos of a float32 price or indicator"),
    ("rt_sin(-V) > 0", "function:rt_sin of a float32 price or indicator"),
    ("C > #std(-C)", "cross:std of a float32 price or indicator"),
    ("C > -#median(-C)", "cross:median of a float32 price or indicator"),
])
def test_float32_refusals_see_through_unary_minus(setup, refusal):
    reason = _fallback_reason(lambda: [_strategy(entry_setup=f"BarNum > 15 and {setup}")], _frame(), BASE)
    assert refusal in reason


# ---------------------------------------------------------------- P7-S2 (review of P7-S)

# 1. compile_static evaluates static formulas with NumPy (library._eval_vectorized, float64 numbers): arithmetic on
#    two float32 operands stays float32, so Exp/RT trigonometry and #std/#median of it run in float32 there.
def _five_price_frame():
    rng = np.random.default_rng(11)
    dates = pd.date_range("2010-01-01", periods=120, freq="D")
    rows = []
    for k in range(5):
        close = 5. + np.cumsum(rng.normal(0, 0.01, len(dates))) + 50 * k
        rows += [dict(date=d, symbol=f"S{k}", O=c, H=c + 0.02, L=c - 0.02, C=c, V=1e6) for d, c in zip(dates, close)]
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


@pytest.mark.parametrize("setup, refusal", [
    ("Exp(H - L) != Exp((H - L) * 1)", "function:exp of a float32"),
    ("rt_cos(H - L) != rt_cos((H - L) * 1)", "function:rt_cos of a float32"),
    ("rt_sin(C * C) > 0", "function:rt_sin of a float32"),
    ("#std(H - L) != #std((H - L) * 1)", "cross:std of a float32"),
    ("#median(H * L) != #median((H * L) * 1)", "cross:median of a float32"),
    ("#std(C / MA(C, 5)) > 0", "cross:std of a float32"),
    ("#std(ROC(C,5) - ROC(C,20)) > 0", "cross:std of a float32"),
])
def test_float32_refusals_follow_numpy_promotion(setup, refusal):
    reason = _fallback_reason(lambda: [_strategy(entry_setup=f"BarNum > 3 and {setup}")], _five_price_frame(), BASE)
    assert refusal in reason


@pytest.mark.parametrize("setup", ["Exp(C[1] - C[2]) > 1", "rt_sin(C * 1) > 0 or Exp(C / 100) > 1",
                                   "#std(C - C[1]) >= 0"])
def test_float64_arguments_still_run(setup):  # control: an offset or a number makes the argument float64
    _strict(lambda: [_strategy(entry_setup=f"BarNum > 3 and {setup}")], _five_price_frame(), BASE, capital=1e9)


# 2. DailySetup on an end-labelled UTC hourly book: the session days are compared label to label.
def _end_labelled_gated():
    frame, strategies = _hourly_gated()
    frame = frame.copy()
    frame.attrs["bar_label"] = "end"
    return frame, strategies


@pytest.mark.parametrize("boundary", [None, "00:00"])
def test_daily_setup_on_end_labelled_utc_days_runs(boundary):
    from tests.test_rust_core_book_features import OPTIONS
    frame, strategies = _end_labelled_gated()
    options = {**OPTIONS, "bar_label": "end", **({"session_boundary_time": boundary} if boundary else {})}
    _strict(lambda: strategies, frame, options)


def test_daily_setup_on_end_labelled_bars_with_a_session_boundary_runs():
    from tests.test_rust_core_book_features import OPTIONS
    frame, strategies = _end_labelled_gated()
    _strict(lambda: strategies, frame, {**OPTIONS, "bar_label": "end", "session_boundary_time": "17:00"})


# 3. An exit quantity reading Shares, FillValue or Side is outside its field contract: Python used to read 0 there
# (no exit); it now refuses the formula at compile, so a requested Rust run falls back and reports that refusal.
@pytest.mark.parametrize("exit_qty, identifier", [("Shares", "fill_shares"), ("Shares * 0.5", "fill_shares"),
                                                  ("FillValue / 1e9", "fill_value"), ("IIF(Side > 0, 0.5, 1)", "side")])
def test_exit_quantity_outside_its_contract_is_refused(exit_qty, identifier):
    with pytest.raises(ValueError, match=f"exit_qty does not support runtime identifiers: {identifier}"):
        _fallback_reason(lambda: [_strategy(entry_setup="C > C[1]", exit_rule="BarsHeld >= 2", exit_qty=exit_qty,
                                            quantity=10., max_positions=1)], _frame(30), BASE, capital=1e6)


@pytest.mark.parametrize("exit_qty", ["PositionShares / 2", "IIF(IsExit, 0.5, 1)", "FillPrice / 1000"])
def test_exit_quantity_inside_its_contract_runs(exit_qty):  # control
    _strict(lambda: [_strategy(entry_setup="C > C[1]", exit_rule="BarsHeld >= 2", exit_qty=exit_qty, quantity=10.,
                               max_positions=1)], _frame(30), BASE, capital=1e6)
