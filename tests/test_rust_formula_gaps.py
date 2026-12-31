"""Rust core formula gaps closed (docs/plans/MISSING_FUNCTIONALITY_PLAN_2026-11-17.md batch 2).

Each formula ran on the Python core and made the Rust core refuse (a strict Rust research batch stopped). The Rust
core must now run it and equal Python.
"""
import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")


def _frame(days=160, symbols=("AAA", "BBB", "CCC", "DDD")):
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for k, symbol in enumerate(symbols):
        close = 100 * np.exp(np.cumsum(rng.normal(0.0005 * (k - 1), 0.02, days)))
        for i, (d, c) in enumerate(zip(dates, close)):
            if symbol == "DDD" and i < 20:
                continue  # listed later
            rows.append(dict(date=d, symbol=symbol, O=c * float(np.clip(1 + rng.normal(0, 0.003), 0.991, 1.009)),
                             H=c * 1.01, L=c * 0.99, C=c, V=1e6))
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


OPTIONS = {"selector_mode": "realtest", "liquidate_on_end": True}


def _strategy(**fields):
    defaults = dict(name="S", side="long", qty_type="percent", quantity=0.1, max_positions=3,
                    entry_setup="BarNum > 30", exit_rule="BarsHeld >= 5")
    return AdvancedStrategy(**{**defaults, **fields})


def _equal_on_rust(strategies, frame=None):
    from photontest.engine.rust.compare import compare_results
    frame = _frame() if frame is None else frame
    reference = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "python"})
    result = run_backtest(strategies, frame, 100000.0, {**OPTIONS, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    trades = [t for r in (reference if isinstance(reference, list) else [reference]) for t in r.get("trades") or []]
    assert trades, "the case must trade to pin anything"
    return reference


@pytest.mark.parametrize("setup", [
    "sqrt(C) > 9.8 and log(C) > 4.55",
    "exp(C / 100) > 2.6",
    "sign(C - C[1]) > 0",
    "sqr(C / 100) > 1.0",
    "Clamp(C / 100, 0.95, 1.05) > 1.0",
    "rt_sin(C * 1) > 0 or rt_cos(C / 2) > 0",
    "rt_sin(C) > 0",
    "rt_tan(C) < 1 and tanh(ROC(C, 5) / 3) > 0.1 and tanh(1000 * C) = 1 and tanh(-1000 * C) = -1",
    "logit(Clamp(C / 200, 0, 1)) > -0.05",
    "nz(C[200], 1) > 0 and BarNum > 30",
])
def test_math_functions_run_on_rust(setup):
    _equal_on_rust([_strategy(entry_setup=f"BarNum > 30 and ({setup})")])


def test_a_script_with_its_own_ema_precision_runs_on_rust(tmp_path):
    import photontest as pt

    _frame().reset_index()[["date", "symbol", "O", "H", "L", "C", "V"]].to_csv(tmp_path / "x.csv", index=False)
    text = """Import:
    DataSource: CSV
    CSVFile: x.csv
    CSVFields: Date, Symbol, Open, High, Low, Close, Volume
Settings:
    AccountSize: 100000
    BarSize: Daily
    EMAPrecision: %s
Strategy: S
    Side: Long
    EntrySetup: C > EMA(C, 10) and RSI(C, 3) < 90
    ExitRule: BarsHeld >= 3
    QtyType: Percent
    Quantity: 10
"""
    def trades(core, precision):
        run = pt.run_rts(tmp_path / "x.rts", source_text=text % precision, engine_options={"core": core}, trial_log=False)
        return [(t["symbol"], t["entry_date"], t["exit_date"], t["shares"]) for t in run.results[0]["trades"]]

    assert trades("rust_only", 50) == trades("python", 50) != trades("rust_only", 0.005)


def test_math_functions_in_a_runtime_exit_and_score_run_on_rust():
    _equal_on_rust([_strategy(entry_setup="BarNum > 30", setup_score="log(C) + sqrt(V) / 1e6",
                              exit_rule="BarsHeld >= 3 and sqrt(BarsHeld) > 1.9")])


@pytest.mark.parametrize("setup", [
    "StdDev(C, 10) > 1.5",
    "StdDev(20) < 2.5",
    "C > MA(C, 20) + StdDev(C, 20)",
])
def test_stddev_runs_on_rust(setup):
    _equal_on_rust([_strategy(entry_setup=f"BarNum > 30 and {setup}")])


def test_stddev_with_available_bars_and_a_gap_runs_on_rust():
    strategy = _strategy(entry_setup="StdDev(C, 50) > 0", setup_score="StdDev(C, 50)")
    reference = run_backtest([strategy], _frame(), 100000.0, {**OPTIONS, "core": "python", "use_available_bars": True})
    from photontest.engine.rust.compare import compare_results
    result = run_backtest([strategy], _frame(), 100000.0, {**OPTIONS, "core": "rust", "use_available_bars": True})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    assert compare_results(reference, result, kind="case").passed


@pytest.mark.parametrize("setup", [
    "C / MA(C, 5) > #median(C / MA(C, 5) * 1)",
    "C >= #highest(C) * 0.97",
    "C <= #lowest(C) * 1.05",
    "(C - #avg(C)) / #std(C * 1) > 0.3",
    "#count(C) >= 4 and C > MA(C, 10)",
    "ROC(C, 5) > #median(ROC(C, 5) * 1)",
])
def test_cross_sectional_aggregates_run_on_rust(setup):
    _equal_on_rust([_strategy(entry_setup=f"BarNum > 30 and {setup}")])


@pytest.mark.parametrize("timeframe, freq, per_day", [("15m", "15min", 96), ("4h", "4h", 6), ("1m", "1min", 1440)])
def test_more_intraday_bar_sizes_run_on_rust(timeframe, freq, per_day):
    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", periods=per_day * 3 if per_day < 1000 else 600, freq=freq)
    frames = []
    for symbol in ("AAA", "BBB"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(dates))))
        frames.append(pd.DataFrame({"O": c, "H": c * 1.002, "L": c * 0.998, "C": c, "V": 1000.0, "date": dates,
                                    "symbol": symbol}))
    frame = pd.concat(frames).set_index(["date", "symbol"]).sort_index()
    frame.attrs["timeframe"] = timeframe
    frame.attrs["bar_label"] = "start"
    options = {**OPTIONS, "timeframe": timeframe, "bars_per_session": per_day, "trading_days_per_year": 365,
               "qty_round_step": 0}
    strategy = _strategy(entry_setup="C > MA(C, 12) and BarNum > 12", exit_rule="BarsHeld >= 6")
    from photontest.engine.rust.compare import compare_results
    reference = run_backtest([strategy], frame, 100000.0, {**options, "core": "python"})
    result = run_backtest([strategy], frame, 100000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    assert compare_results(reference, result, kind="case").passed


@pytest.mark.parametrize("setup", [
    "(C / Highest(C, 10) - #avg(C / Highest(C, 10))) / #std(C / Highest(C, 10) * 1) > 0.5",
    "C / MA(C, 10) > #median(C / MA(C, 10) * 1)",
])
def test_cross_sectional_aggregates_over_many_symbols_run_on_rust(setup):
    """Nine or more symbols: numpy's reduction order shows (pairwise and sequential sums differ from 8 values)."""
    frame = _frame(days=90, symbols=tuple(f"S{k:02d}" for k in range(13)))
    _equal_on_rust([_strategy(entry_setup=f"BarNum > 30 and {setup}", max_positions=6)], frame)


@pytest.mark.parametrize("setup", ["Clamp(ROC(C, 5), -5, 5) <= 5 and BarNum > 2", "Sign(C - C) * 0 = 0 and BarNum > 30"])
def test_clamp_of_a_missing_operand_and_sign_of_zero_on_rust(setup):
    _equal_on_rust([_strategy(entry_setup=setup)])


@pytest.mark.parametrize("setup", ["C < #median(C)", "#std(ROC(C, 5)) > 1", "C / MA(C, 5) > #median(C / MA(C, 5))", "#std(C / Highest(C, 10)) > 0"])
def test_the_median_and_spread_of_a_float32_price_run_on_rust(setup):
    """Python computes the column in the price's own dtype (column_inputs.py)."""
    _equal_on_rust([_strategy(entry_setup=f"BarNum > 30 and {setup}")])


@pytest.mark.parametrize("setup", ["exp(C) > 0"])
def test_exp_of_a_price_stays_on_python(setup):
    """Python keeps a float32 price's dtype in it: the Rust core refuses them."""
    strategy = _strategy(entry_setup=f"BarNum > 30 and {setup}")
    result = run_backtest([strategy], _frame(), 100000.0, {**OPTIONS, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "python" and port.get("core_fallback")


def _target(formula):
    return AdvancedStrategy(name="T", side="long", entry_setup="", exit_rule="", position_mode="target",
                            quantity_expr=formula, qty_type="weight")


def _both_cores(strategies, frame, options=None):
    from photontest.engine.rust.compare import compare_results
    options = {**OPTIONS, **(options or {})}
    reference = run_backtest(strategies, frame, 100000.0, {**options, "core": "python"})
    result = run_backtest(strategies, frame, 100000.0, {**options, "core": "rust"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust" and not port.get("core_fallback"), port.get("core_fallback")
    comparison = compare_results(reference, result, kind="case")
    assert comparison.passed, comparison.text()
    return reference if not isinstance(reference, list) else reference[-1]


@pytest.mark.parametrize("formula", [
    "clamp(if(C[500] > 0, 1, 0), -1, 1)",
    "clamp(0.5, if(C[500] > 0, -1, 0), 1)",
    "clamp(0.5, -1, if(C[500] > 0, 1, 0))",
])
def test_target_clamp_of_a_missing_value_holds_on_both_cores(formula):
    """clamp() of a missing value is missing (DSL reference), which target mode reads as no decision: nothing
    trades. It used to return a bound and hold a full position on every bar."""
    reference = _both_cores([_target(formula)], _frame(days=40, symbols=("AAA",)))
    assert not reference["trades"]
    assert not np.any(np.asarray(reference["net_exposure_frac"], dtype=float))


def test_runtime_clamp_of_a_missing_value_is_missing_on_both_cores():
    """A formula that reads the position (FlatExpr on Python): a missing clamp fires no exit."""
    reference = _equal_on_rust([_strategy(exit_rule="clamp(if(C[500] > 0, 1, 0) + BarsHeld * 0, -1, 1) < 0")])
    assert all(t["exit_date"] == reference["trades"][0]["exit_date"] for t in reference["trades"])


def test_target_clamp_decides_once_its_input_exists():
    reference = _both_cores([_target("clamp(ROC(C, 5) / 2, -0.5, 0.5)")], _frame(days=40, symbols=("AAA",)))
    exposure = np.asarray(reference["net_exposure_frac"], dtype=float)
    assert not np.any(exposure[:6]) and np.any(exposure[7:]), exposure[:10]


def test_target_clamp_of_a_rust_only_missing_value_holds():
    """BarsSince of a condition never true is missing (a Rust-only formula here)."""
    result = run_backtest([_target("clamp(if(BarsSince(C < 0) < 8, 1, 0), -1, 1)")], _frame(days=40, symbols=("AAA",)),
                          100000.0, {**OPTIONS, "core": "rust_only"})
    port = result[-1] if isinstance(result, list) else result
    assert port["core_path"] == "rust"
    assert not port["trades"] and not np.any(np.asarray(port["net_exposure_frac"], dtype=float))


def _session_frame(days=4, per_day=26):
    rng = np.random.default_rng(11)
    stamps = pd.DatetimeIndex([d + pd.Timedelta(minutes=570 + 15 * k)
                               for d in pd.bdate_range("2025-03-03", periods=days) for k in range(per_day)])
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(stamps))))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.001, len(stamps)))
    frame = pd.DataFrame({"O": o, "H": np.maximum(o, c) * 1.002, "L": np.minimum(o, c) * 0.998, "C": c, "V": 1000.0,
                          "date": stamps, "symbol": "AAA"}).set_index(["date", "symbol"])
    frame.attrs["timeframe"] = "15m"
    frame.attrs["bar_label"] = "start"
    return frame, {"timeframe": "15m", "bars_per_session": per_day, "qty_round_step": 0}


@pytest.mark.parametrize("formula", [
    "if(C - SessionOpen > 0, 0.5, 0)",
    "if(SessionOpen + 0 < C, 0.5, 0)",
    "if(SessionOpen / C < 1, 0.5, 0)",
    "if((C - SessionLow) / (SessionHigh - SessionLow + 0.01) > 0.5, 0.5, -0.5)",
])
def test_session_series_in_target_arithmetic_run_on_rust(formula):
    """SessionOpen/High/Low are series like O/H/L: a direct + - / operand runs on Rust and equals Python."""
    frame, options = _session_frame()
    reference = _both_cores([_target(formula)], frame, options)
    assert np.any(np.asarray(reference["net_exposure_frac"], dtype=float))
