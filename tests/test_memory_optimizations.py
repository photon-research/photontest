"""Focused tests for the large-portfolio memory optimizations."""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
import pytest

from photontest import data_value_files
from photontest.data_validation import _validate_ohlcv_frame_strict
from photontest.engine.driver_runtime import stale_close_from_columnar, stale_close_table
from photontest.engine.rust import source_cache
from photontest.research.optimizer import optimize
from photontest.rts_variants import _json_safe
from photontest_bootstrap import _share_rust_threads


def test_stale_close_from_columnar_matches_dense_table():
    # 3 symbols across 6 grid rows with leading NaN, interior holes, and malformed bar (high < low).
    n_rows, n_syms = 6, 3
    rows = np.array([0, 1, 2, 3, 4, 5, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4], dtype=np.int64)
    offsets = np.array([0, 6, 11, 16], dtype=np.int64)
    open_ = np.array([10, 11, np.nan, 13, np.nan, 15, np.nan, 20, np.nan, np.nan, 22, 5, 6, 7, np.nan, 9], dtype=np.float64)
    high = np.array([11, 12, np.nan, 14, np.nan, 16, np.nan, 21, np.nan, np.nan, 23, 6, 5, 8, np.nan, 10], dtype=np.float64)
    low = np.array([9, 10, np.nan, 12, np.nan, 14, np.nan, 19, np.nan, np.nan, 21, 4, 7, 6, np.nan, 8], dtype=np.float64)
    close = np.array([10.5, 11.5, np.nan, 13.5, np.nan, 15.5, np.nan, 20.5, np.nan, np.nan, 22.5, 5.5, 6.5, 7.5, np.nan, 9.5], dtype=np.float64)

    observed = np.zeros((n_rows, n_syms), dtype=bool)
    for j in range(n_syms):
        a, b = int(offsets[j]), int(offsets[j + 1])
        ok = np.isfinite(open_[a:b]) | np.isfinite(high[a:b]) | np.isfinite(low[a:b]) | np.isfinite(close[a:b])
        observed[rows[a:b][ok], j] = True

    for sessions in (None, np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)):
        dense = stale_close_table(observed, sessions)
        want = set(zip(*np.nonzero(dense)))
        sparse_pairs = stale_close_from_columnar(
            n_rows, offsets, rows, open_, high, low, close, sessions,
        )
        got = set(sparse_pairs)
        assert got == want


def test_chunked_strict_validation_preserves_error_priority(monkeypatch):
    import photontest.data_validation as dv

    # Force 3 chunks on a 6-row frame where a lower-priority violation (negative volume)
    # occurs in chunk 0 and a higher-priority violation (non-positive price) occurs in chunk 2.
    monkeypatch.setattr(dv, "_VALIDATE_CHUNK_ROWS", 2)
    df = pd.DataFrame({
        "O": [10.0, 10.0, 10.0, 10.0, -1.0, 10.0],
        "H": [11.0, 11.0, 11.0, 11.0, 11.0, 11.0],
        "L": [9.0, 9.0, 9.0, 9.0, 9.0, 9.0],
        "C": [10.5, 10.5, 10.5, 10.5, 10.5, 10.5],
        "V": [-5.0, 100.0, 100.0, 100.0, 100.0, 100.0],
    })
    with pytest.raises(ValueError, match="positive prices"):
        _validate_ohlcv_frame_strict(df)


def test_source_cache_and_dvf_respect_zero_cache_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOTON_RUST_CACHE_GB", "0")
    source_cache.clear()
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-01", periods=3, freq="D"), ["AAA"]],
        names=["date", "symbol"],
    )
    df = pd.DataFrame(
        {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 100.0},
        index=idx,
    )
    fp = source_cache.fingerprint(df)
    calls = 0

    def _build():
        nonlocal calls
        calls += 1
        return {"built": calls}

    r1 = source_cache.reuse(df, fp, "test_item", _build)
    r2 = source_cache.reuse(df, fp, "test_item", _build)
    assert calls == 2
    assert r1["built"] == 1 and r2["built"] == 2

    dvf = tmp_path / "dvf.csv"
    dvf.write_text("Date,Symbol,Val\n2024-01-01,AAA,1.5\n2024-01-03,AAA,2.5\n")
    parsed = data_value_files._read_data_value_file(dvf)
    assert len(parsed) == 2
    assert len(data_value_files._PARSED) == 0


def test_dvf_numba_valid_positions_parity():
    valid = np.array([
        [True, True],
        [False, True],
        [True, False],
        [False, True],
    ], dtype=bool)
    positions = np.array([0, 1, 2, 3, 0, 1, 2, 3], dtype=np.int64)
    columns = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    nxt = data_value_files._next_valid_positions(valid, positions, columns)
    prv = data_value_files._prev_valid_positions(valid, positions, columns)
    np.testing.assert_array_equal(nxt[:4], [0, 2, 2, 4])
    np.testing.assert_array_equal(nxt[4:], [0, 1, 3, 3])
    np.testing.assert_array_equal(prv[:4], [0, 0, 2, 2])
    np.testing.assert_array_equal(prv[4:], [0, 1, 1, 3])


def test_optimizer_capture_trades_false_omits_trade_lists(monkeypatch):
    import photontest.research.optimizer as opt

    def fake_engine(strategies, cache, initial_capital, options=None):
        return [{
            "name": "Portfolio",
            "equity_curve": [100.0, 105.0, 110.0],
            "final_equity": 110.0,
            "trades": [{"symbol": "AAA", "pnl": 10.0}],
            "metrics": {"total_return": 0.1},
        }]

    monkeypatch.setattr(opt._eng, "run_backtest_advanced_fast", fake_engine)
    res_no_trades = optimize(
        lambda cfg: ([], {}),
        None,
        {"x": [1, 2]},
        objective=lambda m, r: r["final_equity"],
        capture_trades=False,
    )
    assert all(t.trades is None for t in res_no_trades.trials)
    assert [t.objective for t in res_no_trades.trials] == [110.0, 110.0]


def test_rts_variants_json_safe_handles_numpy_and_nonfinite():
    payload = {
        "int": np.int64(7),
        "float": np.float32(1.5),
        "nan": np.float64(float("nan")),
        "inf": float("inf"),
        "bool": np.bool_(True),
        "ts": pd.Timestamp("2024-01-02"),
        "tuple": (np.int32(1), float("-inf")),
        123: "numeric-key",
    }
    out = _json_safe(payload)
    assert out == {
        "int": 7,
        "float": 1.5,
        "nan": None,
        "inf": None,
        "bool": True,
        "ts": "2024-01-02 00:00:00",
        "tuple": [1, None],
        "123": "numeric-key",
    }
    assert type(out["int"]) is int
    assert type(out["bool"]) is bool


def test_bootstrap_splits_default_rust_cache_budget(monkeypatch):
    monkeypatch.delenv("PHOTON_RUST_CACHE_GB", raising=False)
    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    _share_rust_threads(4)
    assert math.isclose(float(os.environ["PHOTON_RUST_CACHE_GB"]), 1.0)

    # Explicit user budget is preserved.
    monkeypatch.setenv("PHOTON_RUST_CACHE_GB", "0.25")
    _share_rust_threads(4)
    assert os.environ["PHOTON_RUST_CACHE_GB"] == "0.25"


def test_named_clock_plans_are_shared_with_the_installed_core():
    # The probe must find the installed core: a failed import silently sends one plan per symbol.
    pytest.importorskip("photon_rust_core")
    from photontest import AdvancedStrategy
    from photontest.engine.rust.sessions import prepare
    from tests.test_rust_dayplan_local import _hourly

    days = pd.bdate_range("2024-01-02", periods=6)
    frame = _hourly({d: range(15, 20) for d in days}, tz="America/Los_Angeles")
    strategy = AdvancedStrategy(name="R", side="long", entry_setup="C > C[1]", exit_rule="BarsHeld >= 1",
                                decision_timeframe="1d")
    sessions = prepare(frame, [strategy], {"timeframe": "1h", "bar_label": "end", "bars_per_session": 5})
    assert sessions.clocks
    assert all(isinstance(clock, dict) and "symbol_plan" in clock for clock in sessions.clocks)
