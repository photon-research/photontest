"""Permissive data validation keeps formula inputs and quarantines bad prices."""

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine import run as run_module
from photontest.engine.rust.dispatch import RustFallbackRefused
from photontest.shared_cache import SharedDataCache


INVALID_ROWS = [
    pytest.param({"H": np.nan}, False, "partial OHLC", id="partial-range"),
    pytest.param({"C": np.nan}, False, "partial OHLC", id="partial-close"),
    pytest.param({"H": 90.}, False, "OHLC invariants", id="inverted-range"),
    pytest.param({"C": 120.}, False, "OHLC invariants", id="close-outside-range"),
    pytest.param({"C": -1.}, False, "positive prices", id="nonpositive"),
    pytest.param({"V": np.nan}, True, "non-finite volume", id="missing-volume"),
]


def _frame():
    dates = pd.bdate_range("2024-01-02", periods=7)
    index = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"])
    return pd.DataFrame(dict(O=100., H=105., L=95., C=100., V=1000.), index=index)


def _patch_row(frame, row, fields):
    frame.loc[frame.index[row], list(fields)] = list(fields.values())


def _strategy(**fields):
    return AdvancedStrategy("A", "long", **({"entry_setup": "BarNum == 1", "exit_rule": "False",
        "entry_time": "next_open", "qty_type": "shares", "quantity": 10.} | fields))


@pytest.fixture(params=[("python", "off", None), ("python", "auto", "core"),
                        ("rust_only", "off", "rust")], ids=["loop", "numba", "rust"])
def backtest(request, monkeypatch):
    core, bar_core, expected = request.param
    paths = []
    simulate = run_module.run_simulation

    def capture(*args, **kwargs):
        state = simulate(*args, **kwargs)
        paths.append(state.core_path)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)

    def run(strategy, frame, mode="warn", **options):
        result = run_module.run_backtest(strategy, frame, 10_000., {
            "core": core, "bar_core": bar_core, "selector_mode": "realtest", "fee_model": "commission",
            "liquidate_on_end": True, "data_validation_mode": mode,
        } | options)
        assert (result["core_path"] if core == "rust_only" else paths[-1]) == expected
        return result

    return run, core == "rust_only"


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
@pytest.mark.parametrize("mode", ["warn", "off"])
def test_market_entry_checks_the_filling_bar(backtest, fields, price_usable, message, mode):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, fields)
    # The second signal is on a clean bar, even when the malformed row has no close.
    strategy = _strategy(entry_setup="BarNum == 2 or BarDate == 20240105")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = run(strategy, frame, mode)
    validation = [w for w in result.get("build_warning_details", []) if w["handler"] == "dataframe_ohlc_validation"]
    emitted = [str(w.message) for w in caught if "SharedDataCache.from_df contains" in str(w.message)
               or "SharedDataCache.from_df violates" in str(w.message)
               or "SharedDataCache.from_df must" in str(w.message)]
    if mode == "warn":
        warning, = validation
        assert warning["stage"] == "cache_build"
        assert warning["fallback_action"] == "continue_with_invalid_data"
        assert message in warning["message"]
        assert len(emitted) == 1 and message in emitted[0]
    else:
        assert not validation and not emitted
    trade, = result["trades"]
    assert trade["entry_price"] == pytest.approx(100.)
    assert trade["entry_date"] == (2 if price_usable else 4)


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
def test_next_open_exit_waits_for_an_executable_bar(backtest, fields, price_usable, message):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 3, fields)
    result = run(_strategy(exit_rule="BarNum == 3", exit_time="next_open"), frame)
    trade, = result["trades"]
    assert trade["entry_date"] == 1
    assert trade["exit_price"] == pytest.approx(100.)
    assert trade["exit_date"] == (3 if price_usable else 4)


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
def test_held_mark_uses_the_last_valid_close(backtest, fields, price_usable, message):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"C": 102.})
    _patch_row(frame, 3, fields)
    _patch_row(frame, 4, {"C": 104.})
    result = run(_strategy(), frame)
    expected = [10_020., 10_000. if price_usable else 10_020., 10_040.]
    curve = list(result["equity_curve"])[2:5]
    assert curve == pytest.approx(expected)


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
@pytest.mark.parametrize("kind,trigger", [("stop", 103.), ("limit", 97.)])
def test_resting_order_needs_an_executable_touch(backtest, fields, price_usable, message, kind, trigger):
    run, _ = backtest
    frame = _frame()
    for row in (0, 1):
        _patch_row(frame, row, {"H": 102., "L": 98.})
    _patch_row(frame, 2, fields)
    strategy = _strategy(entry_time="intraday", **{f"entry_{kind}": str(trigger)})
    result = run(strategy, frame, entry_order_days=4)
    trade, = result["trades"]
    assert trade["entry_price"] == pytest.approx(trigger)
    assert trade["entry_date"] == (2 if price_usable else 3)


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
def test_indicator_still_reads_the_supplied_value(backtest, fields, price_usable, message):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, fields)
    field, value = next(iter(fields.items()))
    normal_value = frame.iloc[3][field]
    substituted = -123. if np.isnan(value) else value
    expected = (substituted + normal_value) / 2
    strategy = _strategy(entry_setup=f"BarDate == 20240105 and MA(NoNan({field}, -123), 2) == {expected}")
    result = run(strategy, frame)
    assert [t["entry_date"] for t in result["trades"]] == [4]


@pytest.mark.parametrize("fields,price_usable,message", INVALID_ROWS)
def test_strict_rejects_malformed_source(backtest, fields, price_usable, message):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, fields)
    with pytest.raises(ValueError, match=message):
        run(_strategy(), frame, "strict")


@pytest.mark.parametrize("source_lifecycle", [False, True])
def test_malformed_final_bar_leaves_a_mark_without_a_fill(backtest, source_lifecycle):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 5, {"C": 104.})
    _patch_row(frame, 6, {"C": 120.})
    with pytest.warns(UserWarning, match="violates OHLC invariants"):
        result = run(_strategy(), frame, rt_source_lifecycle=source_lifecycle)
    assert result["trades"] == []
    assert result["equity_curve"][-1] == pytest.approx(10_040.)


@pytest.mark.parametrize("supplied_close", [60., -1.])
def test_unrealized_profit_reads_the_carried_mark(backtest, supplied_close):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"C": 104.})
    _patch_row(frame, 3, {"C": supplied_close})
    strategy = _strategy(exit_rule="BarDate == 20240105 and unrealized_pct > 0.03", exit_time="next_open")
    result = run(strategy, frame, "off")
    trade, = result["trades"]
    assert trade["exit_date"] == 4


@pytest.mark.parametrize("carry", [False, True])
@pytest.mark.parametrize("close", [103., -1.])
def test_malformed_setup_requires_a_positive_raw_close(backtest, close, carry):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"H": np.nan, "C": close})
    strategy = _strategy(entry_setup="BarDate == 20240104", allow_missing_bar=carry)
    result = run(strategy, frame, "off")
    assert [trade["entry_date"] for trade in result["trades"]] == ([3] if close > 0 else [])


@pytest.mark.parametrize("close", [120., -1.])
def test_next_open_with_carry_skips_a_malformed_destination(backtest, close):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"C": close})
    strategy = _strategy(entry_setup="BarDate == 20240103", allow_missing_bar=True)
    result = run(strategy, frame, "off")
    assert [trade["entry_date"] for trade in result["trades"]] == [3]


def test_this_close_setup_cannot_use_a_malformed_bar(backtest):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"C": 120.})
    strategy = _strategy(entry_time="this_close", entry_setup="BarDate >= 20240104")
    result = run(strategy, frame, "off")
    trade, = result["trades"]
    assert trade["entry_date"] == 3


def test_last_executable_close_carries_in_split_units(backtest):
    run, _ = backtest
    frame = _frame()
    frame["split_ratio"] = [1., 1., 1., 2., 1., 1., 1.]
    _patch_row(frame, 2, {"C": 104.})
    _patch_row(frame, 3, {"O": 50., "H": np.nan, "L": 48., "C": 49.})
    _patch_row(frame, 4, {"O": 50., "H": 55., "L": 48., "C": 60.})
    for row in (5, 6):
        _patch_row(frame, row, {"O": 53., "H": 55., "L": 51., "C": 53.})
    result = run(_strategy(), frame, "off", corporate_action_policy="raw_with_separate_actions",
                 adjustment_policy="raw")
    assert list(result["equity_curve"])[2:6] == pytest.approx([10_040., 10_040., 10_040., 10_060.])
    trade, = result["trades"]
    assert trade["shares"] == 20.


def test_targets_keep_the_position_mark_without_filling_the_bad_bar(backtest):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"C": 104.})
    _patch_row(frame, 3, {"C": 120.})
    strategy = AdvancedStrategy("Target", "long", position_mode="target", entry_setup="", exit_rule="",
                                entry_time="next_open", exit_time="next_open", qty_type="shares",
                                quantity_expr="If(BarNum < 3, 10, 0)")
    result = run(strategy, frame, "off")
    fills = result["target"]["fills"]
    assert [(fill["bar_index"], fill["signed_quantity"]) for fill in fills] == [(1, 10.), (4, -10.)]
    assert list(result["equity_curve"])[2:4] == pytest.approx([10_040., 10_040.])


def test_aggregated_clock_revalidates_bad_prices(backtest):
    run, rust = backtest
    source = _frame()
    days = pd.bdate_range("2024-01-02", periods=len(source))
    hours = pd.DatetimeIndex([day + pd.Timedelta(hours=h) for day in days for h in (10, 11)])
    frame = source.iloc[np.repeat(np.arange(len(days)), 2)].copy()
    frame.index = pd.MultiIndex.from_product([hours, ["A"]], names=["date", "symbol"])
    frame.attrs.update(timeframe="1h", bar_label="end")
    # A finite negative last close survives daily aggregation, so the aggregate is still invalid.
    _patch_row(frame, 3, {"C": -1.})
    strategy = _strategy(decision_timeframe="1d")
    error = RustFallbackRefused if rust else ValueError
    with pytest.warns(UserWarning, match="positive prices"):
        with pytest.raises(error, match="aggregated clock.*invalid OHLCV|non-positive prices|positive prices"):
            run(strategy, frame, bars_per_session=2, timeframe="1h", bar_label="end", time_index_guard="off")


def test_prebuilt_cache_keeps_its_validation_warning(backtest):
    run, _ = backtest
    frame = _frame()
    _patch_row(frame, 2, {"H": np.nan})
    cache = SharedDataCache.from_df(frame, validation_mode="off")
    with pytest.warns(UserWarning, match="pre-built cache contains partial or non-finite OHLC"):
        result = run(_strategy(), cache)
    assert any(w["handler"] == "prebuilt_cache_ohlc_validation" for w in result["build_warning_details"])
