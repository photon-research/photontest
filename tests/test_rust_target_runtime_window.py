"""543: a target formula whose window helper takes a runtime count (MA(C, If(RTDDPct > 0.05, 20, 10))).

The Python loop evaluates it at each decision. The Rust target evaluator (target.rs TargetEnv) has no grid-row context
for such a window, so spec.py refuses it up front: core="rust" runs Python and equals the loop, core="rust_only" raises
RustFallbackRefused before the run (not a run-time "win_avg() is not available" error). A literal window still runs on
Rust.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

pytest.importorskip("photon_rust_core")

RUNTIME_WINDOW = "If(C > MA(C, If(RTDDPct > 0.05, 20, 10)), 100, 0)"
LITERAL_WINDOW = "If(C > MA(C, 10), 100 + 0 * RTDDPct, 0)"


def _rising():
    dates = pd.bdate_range("2024-01-02", periods=30)
    close = np.linspace(100.0, 130.0, 30)
    return pd.DataFrame({"O": close - 0.5, "H": close + 1.0, "L": close - 1.0, "C": close, "V": 1e6},
                        index=pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"]))


def _run(expr, core):
    strategy = AdvancedStrategy(name="T", side="long", position_mode="target", entry_setup="", exit_rule="",
                                quantity_expr=expr, qty_type="shares", entry_time="next_open", exit_time="next_open")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_backtest([strategy], _rising(), 100000.0, {"core": core, "liquidate_on_end": True})
    return [result] if isinstance(result, dict) else list(result)


def _fills(rows):
    row = next(r for r in rows if r.get("target"))
    keys = ("bar_index", "symbol", "signed_quantity", "execution_price")
    return [tuple(f[k] for k in keys) for f in row["target"]["fills"]]


def _no_core_run(monkeypatch):
    # "up front": the refusal comes from spec.py, before the core starts the run (it used to fail at row 0)
    import photon_rust_core

    def started(*args, **kwargs):
        raise AssertionError("the Rust core started a run the spec should have refused")

    monkeypatch.setattr(photon_rust_core, "run_backtest", started)


def test_runtime_window_in_a_target_formula_is_refused_up_front_on_rust_only(monkeypatch):
    from photontest.engine.rust.dispatch import RustFallbackRefused
    _no_core_run(monkeypatch)
    with pytest.raises(RustFallbackRefused, match="win_avg"):
        _run(RUNTIME_WINDOW, "rust_only")


def test_runtime_window_in_a_target_formula_on_rust_equals_the_loop(monkeypatch):
    loop = _run(RUNTIME_WINDOW, "python")
    _no_core_run(monkeypatch)
    rust = _run(RUNTIME_WINDOW, "rust")
    assert all(row.get("core_path") == "python" for row in rust)
    assert _fills(loop), "the formula trades on the rising bars"
    assert _fills(rust) == _fills(loop)


def test_literal_window_in_a_runtime_target_formula_still_runs_on_rust():
    loop = _run(LITERAL_WINDOW, "python")
    rust = _run(LITERAL_WINDOW, "rust_only")
    assert all(row.get("core_path") == "rust" for row in rust)
    assert _fills(loop)
    assert _fills(rust) == _fills(loop)
