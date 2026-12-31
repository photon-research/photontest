"""run_backtest without core runs on the Rust core (owner decision 2026-11-25), next-bar orders too; step sessions and
live steps stay on Python silently; a refused form falls back to Python with one warning and the reason."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine import orders_mode
from photontest.engine.run import run_backtest
from photontest.engine.rust import dispatch
from photontest.engine.rust.dispatch import CoreFallbackWarning
from photontest.engine.session import StepSession
from photontest.engine_advanced_fast import run_backtest_advanced_fast

# The Rust core refuses this option and the Python engine runs the backtest (see test_rust_fallback_warning.py).
UNSUPPORTED = {"alloc_minus_orders": True}
REASON = "option alloc_minus_orders=True is not supported yet"
BASE = {"allocator_mode": "realtest", "selector_mode": "realtest"}


@pytest.fixture(autouse=True)
def _python_engine_default():
    """Overrides the conftest fixture of the same name: this file tests the real default."""
    yield


@pytest.fixture(autouse=True)
def _fresh_warning_memory(monkeypatch):
    monkeypatch.setattr(dispatch, "_warned_reasons", set())


def _frame():
    dates = pd.bdate_range("2024-01-02", periods=60)
    rng = np.random.default_rng(0)
    frames = []
    for symbol in ("A", "B"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, .02, len(dates))))
        frames.append(pd.DataFrame(dict(O=c, H=c * 1.01, L=c * .99, C=c, V=1000.),
                                   index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"])))
    return pd.concat(frames).sort_index()


def _strategies():
    return [AdvancedStrategy(name="S", side="long", entry_setup="MA(C, 3) > MA(C, 10)",
                             exit_rule="MA(C, 3) < MA(C, 10)", qty_type="percent", quantity=0.4, max_positions=2)]


def _rows(result):
    return result if isinstance(result, list) else [result]


def _run(options, frame=None, run=run_backtest):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = _rows(run(_strategies(), _frame() if frame is None else frame, 10_000.0, {**BASE, **options}))
    return rows, [w for w in caught if issubclass(w.category, CoreFallbackWarning)]


@pytest.mark.parametrize("run", [run_backtest, run_backtest_advanced_fast])
def test_plain_backtest_runs_on_rust(run):
    rows, fallbacks = _run({}, run=run)
    assert [r["core_path"] for r in rows] == ["rust"] * len(rows)
    assert not fallbacks and not any("core_fallback" in r for r in rows)
    assert any(r.get("trades") for r in rows)


def test_refused_form_falls_back_with_one_warning():
    rows, fallbacks = _run(UNSUPPORTED)
    assert [str(w.message) for w in fallbacks] == [f"This run uses the slower Python engine: {REASON}."]
    assert all(r["core_path"] == "python" for r in rows)
    assert all(r["core_fallback"] == {"requested": "rust", "reason": REASON} for r in rows)


def test_explicit_python_stays_python():
    rows, fallbacks = _run({"core": "python"})
    assert not fallbacks
    assert not any("core_path" in r or "core_fallback" in r for r in rows)


def _assert_untouched_python(rows, fallbacks):
    assert not fallbacks
    assert not any("core_path" in r or "core_fallback" in r for r in rows)


def _orders_run(options):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with orders_mode.next_bar_orders() as capture:
            rows = _rows(run_backtest(_strategies(), _frame().iloc[:-6], 10_000.0, {**BASE, **options}))
        orders = capture.orders(rows if len(rows) > 1 else rows[0])
    return rows, orders.orders, [str(w.message) for w in caught if issubclass(w.category, CoreFallbackWarning)]


def test_next_bar_orders_run_on_rust_and_say_when_they_cannot():
    rows, orders, notes = _orders_run({})
    assert {r["core_path"] for r in rows} == {"rust"} and not notes and len(orders)
    keys = ["strategy", "symbol", "action", "side", "order_type", "boundary", "quantity"]
    pd.testing.assert_frame_equal(orders[keys], _orders_run({"core": "python"})[1][keys])
    rows, orders, notes = _orders_run(UNSUPPORTED)  # one capture for both tries: no order comes twice
    assert notes == [f"This run uses the slower Python engine: {REASON}."] and {r["core_path"] for r in rows} == {"python"}
    assert not orders.duplicated(["strategy", "symbol", "action", "order_type"]).any()


def test_a_run_with_a_seed_says_that_python_runs_it():
    rows, fallbacks = _run({"stale_symbols": {}})
    assert [str(w.message) for w in fallbacks] == [
        "This run uses the slower Python engine: live step input stale_symbols runs on the Python engine."]
    assert all(r["core_path"] == "python" for r in rows)


def test_a_live_step_keeps_the_core_it_names():
    """A live step without ``core`` is a book on the Python engine: it stays there, without a word."""
    options = {"_live_step": True, "seed": {}}
    assert dispatch.with_engine_default(options) is options


def test_step_session_stays_python():
    frame = _frame()
    dates = frame.index.get_level_values("date").unique()
    session = StepSession(lambda end: run_backtest(_strategies(), frame.loc[:end], 10_000.0, dict(BASE)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        session.advance(dates[-2])
        session.advance(dates[-1])
    _assert_untouched_python(_rows(session.result), [w for w in caught if issubclass(w.category, CoreFallbackWarning)])


def test_rt_compare_native_lookahead_stays_python():
    assert dispatch.with_engine_default({"rt_compare_native_lookahead": True})["core"] == "python"


def test_default_rule_keeps_options_untouched_where_python_stays():
    options = {"core": "rust_only"}
    assert dispatch.with_engine_default(options) is options
    assert dispatch.with_engine_default(None) == {"core": "rust"}


def test_an_allocator_trace_request_runs_on_python_with_its_reason():
    """The Rust core records no allocator trace: a run asking for one falls back by name instead of dropping it."""
    import pytest as _pytest
    from photontest.engine.rust.dispatch import RustFallbackRefused

    with _pytest.raises(RustFallbackRefused, match="allocator traces"):
        _run({"core": "rust_only", "trace_strategies": ["Demo"]})


@pytest.mark.parametrize("name", ["daily_daily_hourly", "minute_source_hourly"])
def test_the_examples_with_two_bar_sizes_run_on_the_fast_engine(name, capsys):
    import runpy
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "examples" / "intraday_mtf"
    with warnings.catch_warnings():
        warnings.simplefilter("error", CoreFallbackWarning)
        runpy.run_path(str(folder / f"{name}.py"), run_name="__main__")
    assert "final equity" in capsys.readouterr().out


@pytest.mark.parametrize("name", ["bollinger_bands_strategies", "enhanced_strategies"])
def test_the_strategy_examples_use_what_the_fast_engine_has(name, capsys):
    import runpy
    from pathlib import Path

    with warnings.catch_warnings():
        warnings.simplefilter("error", CoreFallbackWarning)
        runpy.run_path(str(Path(__file__).resolve().parents[1] / "examples" / f"{name}.py"), run_name="__main__")
    assert "slower Python engine" not in capsys.readouterr().out


@pytest.mark.parametrize("table", [np.asarray, lambda m: pd.DataFrame(m)])
def test_an_option_given_as_a_table_is_refused_by_name(table):
    """The option check compared the table with the default value and stopped the run: "truth value of an array"."""
    frame = _frame()
    splits = np.ones((60, 2))
    splits[-1, 0] = 2.0
    options = {"split_matrix": table(splits)}
    reason = "option split_matrix given as a table is not supported yet"
    (row,), caught = _run(options, frame)
    assert (row["core_path"], row["core_fallback"]["reason"]) == ("python", reason) and len(caught) == 1
    (python,), _ = _run({**options, "core": "python"}, frame)
    np.testing.assert_array_equal(row["equity_curve"], python["equity_curve"])
    with pytest.raises(dispatch.RustFallbackRefused, match=reason):
        _run({**options, "core": "rust_only"}, frame)


@pytest.mark.parametrize("option", [
    {"fill_latency_bars": 0}, {"pyramid_trailing_stop_pct": 0.0}, {"alloc_base_mode": "portfolio_equity"},
    {"alloc_minus_orders": False}, {"exposure_groups": []}, {"include_orders": False}, {"symbol_skip_mode": "warn"},
    {"include_lists": {}}, {"strat_data": {}}, {"exit_stop_time": "intraday"}, {"exit_limit_time": "intraday"},
    {"missing_data_policy": "drop"}, {"split_policy": "split_adjusted"}, {"timeframe": "daily"},
], ids=lambda option: next(iter(option)))
def test_an_option_that_asks_for_nothing_runs_on_rust_like_the_run_without_it(option):
    plain, _ = _run({})
    rows, fallbacks = _run({**option, "core": "rust_only"})
    assert [r["core_path"] for r in rows] == ["rust"] * len(rows) and not fallbacks
    assert [r["trades"] for r in rows] == [r["trades"] for r in plain]
    assert [list(r["equity_curve"]) for r in rows] == [list(r["equity_curve"]) for r in plain]


def test_the_word_daily_stays_out_of_live():
    """Live's price readers know 1d alone: they would take daily for bars inside the day."""
    with orders_mode.next_bar_orders(), pytest.raises(dispatch.RustFallbackRefused, match="not live or on paper yet"):
        run_backtest(_strategies(), _frame(), 10_000.0, {**BASE, "timeframe": "daily", "core": "rust_only", "_live_step": True})


def test_stratdata_says_its_own_name():
    rows, fallbacks = _run({"strat_data": {"EqMA": "MA(S.Equity, 20)"}})
    assert [str(w.message) for w in fallbacks] == ["This run uses the slower Python engine: StratData is not in the fast engine yet."]
