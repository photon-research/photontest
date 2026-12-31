"""The `core: rust` option: the Python engine runs the whole backtest when the Rust core cannot, and says why."""
from __future__ import annotations

import pytest

from photontest.engine import orders_mode
from photontest.engine.run import run_backtest
from photontest.engine.rust import dispatch
from photontest.engine.rust.compare import compare_results
from tests.engine_corpus import CORPUS as CASES, result_items
from tests.rust_core_reference import python_carry_reference  # noqa: F401


def _strip(rows):
    keep = []
    for row in rows:
        row = dict(row)
        row.pop("core_path", None)
        row.pop("core_fallback", None)
        keep.append(row)
    return keep


def test_rust_request_falls_back_to_python_with_identical_results_and_a_reason(monkeypatch):
    def unsupported(*args, **kwargs):
        raise dispatch.RustUnsupported("unsupported test feature")

    # Keep the dispatch contract independent of which corpus features Rust now supports.
    monkeypatch.setattr(dispatch, "_run_rust", unsupported)
    case = CASES[0]
    strategies, frame, options = case.build()
    reference = result_items(run_backtest(strategies, frame, case.initial_capital, options))
    strategies, frame, options = case.build()
    got = result_items(run_backtest(strategies, frame, case.initial_capital, {**options, "core": "rust"}))
    assert [r["core_path"] for r in got] == ["python"] * len(got)
    assert all(r["core_fallback"]["requested"] == "rust" and r["core_fallback"]["reason"] for r in got)
    assert repr(_strip(got)) == repr(_strip(reference))


def test_default_core_leaves_results_unmarked():
    case = CASES[0]
    strategies, frame, options = case.build()
    assert all("core_path" not in r for r in result_items(run_backtest(strategies, frame, case.initial_capital, options)))


def test_python_hooks_are_refused_before_lowering_and_orders_are_not():
    class Hooked:
        def on_bar(self, *args):
            return None

    assert dispatch._refusal([Hooked()], {"core": "rust"}) == "Python strategy: runs on the Python engine"
    assert dispatch.python_run_line(dispatch.PYTHON_STRATEGY) == "Python strategy: runs on the Python engine."
    with orders_mode.next_bar_orders():
        assert dispatch._refusal([], {"core": "rust"}) is None


def test_requested_reads_the_option():
    assert dispatch.requested({"core": "rust"})
    assert dispatch.requested({"core": " Rust "})
    assert not dispatch.requested({"core": "python"})
    assert not dispatch.requested({})
    assert not dispatch.requested(None)


def test_backtest_default_keeps_an_explicit_core():
    from photontest.engine.rust.dispatch import with_backtest_default

    assert with_backtest_default(None) == {"core": "rust"}
    assert with_backtest_default({"core": None, "x": 1}) == {"core": "rust", "x": 1}
    assert with_backtest_default({"core": "python"}) == {"core": "python"}
    # The private crypto book comparison option refuses the Rust core, so its default is Python.
    assert with_backtest_default({"rt_compare_native_lookahead": True})["core"] == "python"
    assert with_backtest_default({"rt_compare_native_lookahead": False})["core"] == "rust"


def test_engine_run_backtest_without_core_stays_on_python():
    """Live tools and reconciliation replays call the engine directly; only research entry points default to Rust."""
    import numpy as np
    import pandas as pd
    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-01-02", periods=5)
    closes = np.arange(100., 105.)
    frame = pd.DataFrame(dict(O=closes, H=closes + 1., L=closes - 1., C=closes, V=1000.),
                         index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]))
    strategy = AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", exit_rule="False",
                                qty_type="shares", quantity=1.)
    result = run_backtest([strategy], frame, 10_000.0, {"allocator_mode": "realtest", "selector_mode": "realtest"})
    rows = result if isinstance(result, list) else [result]
    assert all(row.get("core_path", "python") == "python" and not row.get("core_fallback") for row in rows)


def test_strict_window_execution_warmup_runs_on_rust_and_matches_python():
    # run.py delays the first executable bar by the strict-window warm-up; the Rust start row does the same.
    case = next(c for c in CASES if c.name == "daily_extern_skip_pyramid_costs")
    for extra in ({}, {"rt_execution_warmup": False}, {"start_idx": 0}):
        strategies, frame, options = case.build()
        options = {**options, "use_available_bars": False, **extra}
        candidate = run_backtest(strategies, frame, case.initial_capital, {**options, "core": "rust"})
        assert {(r["core_path"], r.get("core_fallback")) for r in result_items(candidate)} == {("rust", None)}
        strategies, frame, _ = case.build()
        reference = run_backtest(strategies, frame, case.initial_capital, options)
        report = compare_results(reference, candidate, kind="case")
        assert report.passed, report.text()


@pytest.mark.parametrize("key", ["_live_step", "_item_row"])
def test_a_shape_that_is_not_live_yet_is_refused_only_while_live_asks(monkeypatch, key):
    from photontest.engine.rust import spec

    def core(*_):
        dispatch.not_live("EntrySkip")
        return [{}]

    monkeypatch.setattr(spec, "run", core)
    assert len(dispatch._run_rust([], None, 1.0, {})) == 1
    with pytest.raises(dispatch.RustUnsupported, match="EntrySkip runs in tests only, not live or on paper yet"):
        dispatch._run_rust([], None, 1.0, {key: 1})
    assert len(dispatch._run_rust([], None, 1.0, {})) == 1


def test_a_test_says_what_live_does_not_take_yet(monkeypatch):
    from photontest.engine.rust import spec

    def run(*_):
        dispatch.not_live("ADL")
        dispatch.not_live("ADL")
        return [{}, {}]

    monkeypatch.setattr(spec, "run", run)
    said = "For tests only so far, live and paper trading do not take it yet: ADL"
    for row in dispatch._run_rust([], None, 1.0, {}):
        assert row == {"tests_only": said}
