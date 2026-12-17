"""Native Connors RSI (crsi) — implemented in-engine because the maintained
pandas-ta-classic package does not carry it (and the original pandas_ta is
abandoned). These tests pin the component math and the engine wiring so the
indicator stays correct without any external pandas-ta dependency.
"""
import numpy as np

from photontest.indicators_v2 import (
    _percent_rank_2d,
    _streak_2d,
    crsi_2d,
    rsi_2d,
    roc_2d,
)


def test_streak_counts_up_down_runs():
    # closes: up, up, down, down, down, flat, up
    c = np.array([[10.0], [11.0], [12.0], [11.0], [10.0], [9.0], [9.0], [10.0]], dtype=np.float32)
    streak = _streak_2d(c)[:, 0]
    # bar0 has no prior -> 0; then +1,+2,-1,-2,-3,0,+1
    assert list(streak) == [0.0, 1.0, 2.0, -1.0, -2.0, -3.0, 0.0, 1.0]


def test_percent_rank_trailing_window_excludes_current():
    # values 1..6; with length=3, bar at index 3 (value 4) ranks vs [1,2,3] -> all below -> 100
    arr = np.array([[1.0], [2.0], [3.0], [4.0], [0.0]], dtype=np.float32)
    pr = _percent_rank_2d(arr, 3)[:, 0]
    assert np.isnan(pr[0]) and np.isnan(pr[1]) and np.isnan(pr[2])
    assert pr[3] == 100.0           # 4 > all of [1,2,3]
    assert pr[4] == 0.0             # 0 > none of [2,3,4]


def test_crsi_equals_mean_of_three_components():
    rng = np.cumsum(np.sin(np.arange(120) * 0.3)) * 0.5 + 100.0
    C = rng.reshape(-1, 1).astype(np.float32)
    rsi_len, streak_len, rank_len = 3, 2, 100

    out = crsi_2d(C, rsi_len, streak_len, rank_len)
    expected = (
        rsi_2d(C, rsi_len).astype(np.float64)
        + rsi_2d(_streak_2d(C).astype(np.float32), streak_len).astype(np.float64)
        + _percent_rank_2d(roc_2d(C, 1), rank_len)
    ) / 3.0

    mask = np.isfinite(expected)
    assert mask.any()
    np.testing.assert_allclose(out[mask], expected[mask].astype(np.float32), rtol=1e-5, atol=1e-4)


def test_crsi_bounded_and_shaped():
    rng = np.cumsum(np.cos(np.arange(200) * 0.21)) + 50.0
    C = np.column_stack([rng, rng[::-1] + 10.0]).astype(np.float32)
    out = crsi_2d(C, 3, 2, 100)
    assert out.shape == C.shape
    finite = out[np.isfinite(out)]
    assert finite.size > 0
    assert finite.min() >= 0.0 and finite.max() <= 100.0


def test_crsi_no_external_pandas_ta_dependency(monkeypatch):
    # crsi must not import any pandas-ta package: block both to prove independence.
    import builtins

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name in {"pandas_ta", "pandas_ta_classic"}:
            raise AssertionError(f"crsi_2d must not import {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _blocked_import)
    C = (np.cumsum(np.ones(60)) + 100.0).reshape(-1, 1).astype(np.float32)
    out = crsi_2d(C, 3, 2, 50)
    assert out.shape == C.shape
