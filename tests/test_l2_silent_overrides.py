"""L2 (docs/plans/LEGACY_LAYER_REMOVAL_PLAN_2026-11-16.md): no silent substitute for a user's own input.

Each run-level control runs on the Python loop (bar_core='off') and on the Numba core (bar_core='auto',
core_path == 'core'); the two must agree."""
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.options import validate_photon_options
from photontest.engine.run import run_backtest


def _frame(rows=60, symbols=("AAA", "BBB", "CCC")):
    dates = pd.date_range("2024-01-01", periods=rows, freq="D")
    frames = []
    for i, symbol in enumerate(symbols):
        k = np.arange(rows)
        close = 40 + .15 * k * (i - 1) + 2 * np.sin(k * .3 * (i + 1))
        frames.append(pd.DataFrame({"date": dates, "symbol": symbol, "O": close, "H": close + 1,
                                    "L": close - 1, "C": close, "V": 1000. + k}))
    return pd.concat(frames).set_index(["date", "symbol"]).sort_index()


def _strategy(**fields):
    return AdvancedStrategy(**dict(name="S", side="long", entry_setup="C > 0", exit_rule="bars_held == 2",
                                   setup_score="C", qty_type="percent", quantity=0.2, max_positions=2) | fields)


def _both(strategies, options=None, frame=None, monkeypatch=None):
    """The same run on the Python loop and on the Numba core: same trades and equity; the core really ran."""
    frame = _frame() if frame is None else frame
    paths, results = [], {}
    real = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_module, "run_simulation", capture)
        for bar_core in ("off", "auto"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                results[bar_core] = run_backtest(strategies, frame, 100_000,
                                                 {**dict(options or {}), "bar_core": bar_core})
    assert paths == [None, "core"], paths
    keys = {key: [(t["symbol"], t["entry_date"], t["exit_date"], t["shares"]) for t in result["trades"]]
            for key, result in results.items()}
    assert keys["off"] == keys["auto"]
    np.testing.assert_array_equal(results["off"]["equity_curve"], results["auto"]["equity_curve"])
    return results["auto"]


def _trades(strategies, options=None, frame=None):
    return _both(strategies, options, frame)["trades"]


# --- 1. ROC30 / MA20 shorthand: the user's own Library item or column wins ------------------------------

@pytest.mark.parametrize("field", ["entry_setup", "setup_skip"])
def test_a_library_item_named_like_shorthand_is_the_users_item(field):
    # Library MA20 = 0, so "MA20 > 1" is false; the built-in MA(20) of these prices (about 40) is true.
    rule = {"entry_setup": "MA20 > 1"} if field == "entry_setup" else {"setup_skip": "MA20 > 1"}
    trades = _trades([_strategy(**rule)], {"library": {"MA20": "C * 0"}})
    assert (len(trades) == 0) if field == "entry_setup" else (len(trades) > 0)


def test_a_data_column_named_like_shorthand_is_the_users_column():
    frame = _frame()
    frame["MA20"] = 0.0
    assert _trades([_strategy(entry_setup="MA20 > 1")], frame=frame) == []


def test_undefined_shorthand_is_still_the_indicator():
    assert _trades([_strategy(entry_setup="MA20 > 1")])


@pytest.mark.parametrize("define", ["library", "column", "none"])
def test_shorthand_names_match_on_the_rust_core(define):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    frame, options = _frame(), {}
    if define == "library":
        options = {"library": {"MA20": "C * 0"}}
    elif define == "column":
        frame["MA20"] = 0.0
    strategies = [_strategy(entry_setup="MA20 > 1 or C < 30")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = run_backtest(strategies, frame, 100_000, dict(options))
        candidate = run_backtest(strategies, frame, 100_000, {**options, "core": "rust"})
    assert not candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


# --- 2. Invalid option values are errors, not defaults ----------------------------------------------------

@pytest.mark.parametrize("options,message", [
    ({"working_order_priority": "bogus"}, "working_order_priority"),
    ({"qty_round_mode": "bogus"}, "qty_round_mode"),
    ({"statsgroup_exited_this_bar_mode": "bogus"}, "statsgroup_exited_this_bar_mode"),
    ({"AccountType": "bogus"}, "AccountType"),
    ({"rt_selection_mode": "turns"}, "rt_selection_mode"),
    ({"rt_selection_mode": "bogus"}, "rt_selection_mode"),
    ({"entry_order_days": -5}, "entry_order_days"),
    ({"entry_order_days": "two"}, "entry_order_days"),
    ({"entry_order_calendar_days": 0}, "entry_order_calendar_days"),
    ({"entry_order_calendar_days": "two"}, "entry_order_calendar_days"),
    ({"qty_round_step": -1.0}, "qty_round_step"),
    ({"qty_round_step": float("nan")}, "qty_round_step"),
    ({"qty_round_step": "lot"}, "qty_round_step"),
    ({"data_validation_mode": "bogus"}, "data_validation_mode"),
    ({"symbol_skip_mode": "bogus"}, "symbol_skip_mode"),
])
def test_invalid_option_values_are_errors_not_defaults(options, message):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises((ValueError, TypeError), match=message):
            validate_photon_options(options)


@pytest.mark.parametrize("key", ["data_validation_mode", "symbol_skip_mode"])
def test_invalid_data_validation_modes_are_errors(key):
    with pytest.raises(ValueError, match=key):
        run_backtest([_strategy()], _frame(), 100_000, {key: "bogus"})


# --- 3. PhotonDesk keeps a commission_rate ----------------------------------------------------------------

def test_photondesk_keeps_commission_rate():
    from photontest.app_services.services.engine_options_schema import sanitize_engine_options

    clean, _, errors = sanitize_engine_options({"commission_rate": 0.01}, fill_defaults=True)
    assert not errors and "entry_fee_rate" not in clean and "exit_fee_rate" not in clean
    resolved = validate_photon_options({"commission_rate": clean["commission_rate"]})
    assert resolved["entry_fee_rate"] == resolved["exit_fee_rate"] == 0.01
    clean, _, _ = sanitize_engine_options({"commission_rate": 0.01, "entry_fee_rate": 0.02}, fill_defaults=True)
    assert clean["entry_fee_rate"] == 0.02 and "exit_fee_rate" not in clean


# --- 4. A computed (default) indicator never replaces a data column ---------------------------------------

@pytest.mark.parametrize("column", ["RSI", "volume_ratio"])
def test_a_computed_default_indicator_never_replaces_a_data_column(column):
    # WMA runs the V1 indicator fallback, which used to add its default set (RSI, volume_ratio, ...).
    frame = _frame()
    frame[column] = -1.0
    assert _trades([_strategy(entry_setup=f"{column} > 0", setup_score="WMA(C,5)")], frame=frame) == []


@pytest.mark.parametrize("column", ["RSI", "volume_ratio"])
def test_a_probe_never_replaces_a_data_column_with_a_default_indicator(column):
    from photontest.app_services.adapters.photontest_adapter import _compile_probe_portfolio

    frame = _frame()
    frame[column] = -1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = _compile_probe_portfolio(_strategy(entry_setup=f"{column} > 0", setup_score="WMA(C,5)"), frame)
    np.testing.assert_array_equal(compiled.matrices[column], -1.0)


@pytest.mark.parametrize("column", ["RSI_5", "RSI", "MA20"])
def test_a_clocked_strategy_reads_the_data_column_not_the_computed_indicator(column):
    # The strategy clock built its own indicators (and lowered MA20 shorthand) over a data column of that name.
    frame = _frame(120)
    frame[column] = -1.0
    assert _trades([_strategy(entry_setup=f"{column} > 0", decision_timeframe="1w")], frame=frame) == []
    assert _trades([_strategy(entry_setup="C > 0", decision_timeframe="1w")], frame=frame)


@pytest.mark.parametrize("column", ["RSI", "volume_ratio"])
def test_a_scan_never_replaces_a_data_column_with_a_default_indicator(column):
    from photontest.research.scan import ScanSpec, run_scan

    frame = _frame()
    frame[column] = -1.0
    result = run_scan(ScanSpec(columns={"value": column, "smooth": "WMA(C,5)"}), frame).to_pandas()
    assert (result["value"] == -1.0).all()


# --- 5. BarNum / bar_num data columns are refused ---------------------------------------------------------

@pytest.mark.parametrize("column", ["BarNum", "bar_num", "barnum"])
def test_a_data_column_named_like_the_bar_counter_is_refused(column):
    frame = _frame()
    frame[column] = 100.0
    with pytest.raises(ValueError, match=column):
        run_backtest([_strategy(entry_setup=f"{column} == 100")], frame, 100_000, {})


def test_a_probe_refuses_a_data_column_named_like_the_bar_counter():
    from photontest.app_services.adapters.photontest_adapter import _compile_probe_portfolio

    frame = _frame()
    frame["BarNum"] = 100.0
    with pytest.raises(ValueError, match="BarNum"):
        _compile_probe_portfolio(_strategy(entry_setup="BarNum == 100"), frame)


# --- 6. Columns named like account cash flows are data, never cash flows ----------------------------------

@pytest.mark.parametrize("column", ["cash_in_out", "CashInOut", "fees_in_out", "FeesInOut"])
def test_a_data_column_named_like_a_cash_flow_is_not_a_cash_flow(column):
    # One symbol: the (D, 1) column used to be raveled into the account's per-bar cash flow series.
    plain = _frame(symbols=("AAA",))
    plain[column] = 0.0
    flagged = plain.copy()
    flagged.loc[flagged.index[20], column] = 50_000.0
    strategy = _strategy(entry_setup=f"{column} >= 0")  # the column stays readable by formulas
    reference = _both([strategy], frame=plain)
    result = _both([strategy], frame=flagged)
    np.testing.assert_array_equal(result["equity_curve"], reference["equity_curve"])


def test_a_futures_roll_cost_column_needs_an_explicit_policy():
    frame = _frame()
    frame["futures_roll_cost"] = 0.0
    with pytest.raises(ValueError, match="roll_cost_policy"):
        run_backtest([_strategy()], frame, 100_000, {})
    with pytest.raises(ValueError, match="roll_cost_policy='none' conflicts"):
        run_backtest([_strategy()], frame, 100_000, {"roll_cost_policy": "none"})


# --- 7. *_avail names: the available-bar value or an error ------------------------------------------------

LIBRARY_MODE = {"use_library_data_block": True, "rt_use_available_bars": True}


def test_a_data_column_has_no_available_bar_alias():
    # Library data-block mode used to alias every matrix X to X_avail, so a column read as sig_avail was the
    # column itself, whatever window it was computed with.
    frame = _frame()
    frame["sig"] = 1.0
    with pytest.raises(Exception, match="(?i)sig_avail"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_backtest([_strategy(entry_setup="sig_avail > 0")], frame, 100_000, LIBRARY_MODE)


def test_a_clocked_data_column_has_no_available_bar_alias():
    frame = _frame(120)
    frame["sig"] = 1.0
    with pytest.raises(Exception, match="(?i)sig_avail"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_backtest([_strategy(entry_setup="sig_avail > 0", decision_timeframe="1w")], frame, 100_000, {})


def test_an_available_bar_indicator_reads_the_available_bars_in_library_mode():
    # Highest(H, min(BarNum, 50)) is the high over the bars so far; full-window it is NaN for 49 bars.
    early = _trades([_strategy(entry_setup="BarNum == 3 and highest_H_50_avail > 0", exit_rule="bars_held == 1")],
                    LIBRARY_MODE)
    assert early and all(int(t["entry_date"]) <= 4 for t in early)


def test_the_rust_core_refuses_a_bar_counter_column_too():
    # Rust read the engine's counter, not the column; the glue refuses it, and [PY] then refuses the run.
    pytest.importorskip("photon_rust_core")
    frame = _frame()
    frame["BarNum"] = 100.0
    with pytest.raises(ValueError, match="BarNum"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            run_backtest([_strategy(entry_setup="BarNum == 100")], frame, 100_000, {"core": "rust"})


@pytest.mark.parametrize("column", ["cash_in_out", "FeesInOut"])
def test_a_cash_flow_named_column_matches_on_the_rust_core(column):
    pytest.importorskip("photon_rust_core")
    from photontest.engine.rust.compare import compare_results

    frame = _frame(symbols=("AAA",))
    frame[column] = 0.0
    frame.loc[frame.index[20], column] = 50_000.0
    strategies = [_strategy(entry_setup=f"{column} >= 0")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = run_backtest(strategies, frame, 100_000, {})
        candidate = run_backtest(strategies, frame, 100_000, {"core": "rust"})
    assert candidate["core_path"] == "rust" and not candidate.get("core_fallback")
    report = compare_results(reference, candidate, kind="case")
    assert report.passed, report.text()


@pytest.mark.parametrize("field", ["commission_fixed", "commission_rate", "entry_commission_rate"])
def test_a_declared_zero_strategy_commission_runs_under_price_impact(field):
    # A zero cost loses nothing under any fee model; a nonzero one under price_impact is refused.
    assert _trades([_strategy(**{field: 0.0})]) == _trades([_strategy()])
    with pytest.raises(ValueError, match="per-strategy commission"):
        run_backtest([_strategy(**{field: 1.0})], _frame(), 100_000, {})
