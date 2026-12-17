"""Rust-core columns reused between runs in one process equal a fresh run's (cache.rs)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest
from photontest.engine.rust.compare import compare_results

photon_rust_core = pytest.importorskip("photon_rust_core")

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest", fee_model="commission",
               bar_core="off", liquidate_on_end=True, qty_round_step=0, core="rust")


def _frame(scale=1.0):
    dates = pd.bdate_range("2024-01-02", periods=80)
    rng = np.random.default_rng(7)
    parts = []
    for k, name in enumerate(["AAA", "BBB", "CCC"]):
        close = 100. * np.cumprod(1 + rng.normal(0, 0.02, len(dates))) * scale + k
        parts.append(pd.DataFrame(dict(O=close * 0.995, H=close * 1.01, L=close * 0.985, C=close, V=1000. + k),
                                  index=pd.MultiIndex.from_product([dates, [name]], names=["date", "symbol"])))
    return pd.concat(parts).sort_index()


def _strategies(length=5):
    return [AdvancedStrategy(name="S", side="long", entry_setup=f"C > MA(C, {length}) and Highest(H, 10) > L",
                             entry_time="next_open", exit_rule="BarsHeld >= 3", exit_time="this_close",
                             qty_type="shares", quantity=10.)]


def _fresh(strategies, frame):
    photon_rust_core.clear_reuse()
    return run_backtest(strategies, frame, 100_000., OPTIONS)


def _same(a, b):
    assert a["core_path"] == b["core_path"] == "rust"
    assert a["equity_curve"] == b["equity_curve"] and a["trades"] == b["trades"]


def test_a_repeat_run_reuses_columns_that_equal_their_recomputation(monkeypatch):
    first = _fresh(_strategies(), _frame())
    entries, size = photon_rust_core.reuse_stats()
    assert entries > 0 and size > 0
    monkeypatch.setenv("PHOTON_RUST_CACHE_CHECK", "1")  # every reused column is recomputed and compared
    _same(first, run_backtest(_strategies(), _frame(), 100_000., OPTIONS))


def test_reuse_check_preserves_orders_and_equity_on_a_panel_with_missing_rows(monkeypatch):
    frame = _frame().drop(index=(pd.Timestamp("2024-02-02"), "BBB"))
    first = _fresh(_strategies(), frame)
    assert first["trades"] and photon_rust_core.reuse_stats()[0] > 0
    monkeypatch.setenv("PHOTON_RUST_CACHE_CHECK", "1")
    checked = run_backtest(_strategies(), frame, 100_000., {**OPTIONS, "core": "rust_only"})
    _same(first, checked)
    reference = run_backtest(_strategies(), frame, 100_000., {**OPTIONS, "core": "python"})
    report = compare_results(reference, checked, kind="case", exact=False)
    assert report.passed, report.text()


def test_changed_formulas_and_changed_data_give_the_fresh_result(monkeypatch):
    _fresh(_strategies(), _frame())
    _same(run_backtest(_strategies(7), _frame(), 100_000., OPTIONS), _fresh(_strategies(7), _frame()))
    _fresh(_strategies(), _frame())
    _same(run_backtest(_strategies(), _frame(1.01), 100_000., OPTIONS), _fresh(_strategies(), _frame(1.01)))


def test_reuse_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("PHOTON_RUST_CACHE_GB", "0")
    _same(_fresh(_strategies(), _frame()), run_backtest(_strategies(), _frame(), 100_000., OPTIONS))
    assert photon_rust_core.reuse_stats() == (0, 0)


def test_a_cli_test_run_turns_reuse_off_only_for_itself(monkeypatch):
    import os

    import photontest.cli
    import photontest.realtest_execution as execution

    monkeypatch.delenv("PHOTON_RUST_CACHE_GB", raising=False)
    seen = []

    def refuse(*_args, **_kwargs):
        seen.append(os.environ.get("PHOTON_RUST_CACHE_GB"))
        raise ValueError("stop here")

    monkeypatch.setattr(execution, "run_rts", refuse)
    assert photontest.cli.main(["-test", "missing.rts"]) != 0
    assert seen == ["0"]
    assert "PHOTON_RUST_CACHE_GB" not in os.environ
