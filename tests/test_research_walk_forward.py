"""P3-D2: true walk-forward optimization (nested D1 optimizer, OOS scoring)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from dataclasses import replace

from photontest.research.portfolio_adapter import serialize_wfo_result
from photontest.research.walk_forward import walk_forward_optimize


def _df(closes, symbol="AAA"):
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    idx, data = [], {"O": [], "H": [], "L": [], "C": [], "V": []}
    for d, c in zip(dates, closes):
        idx.append((d, symbol))
        data["O"].append(c - 0.2); data["H"].append(c + 0.5)
        data["L"].append(c - 0.5); data["C"].append(float(c)); data["V"].append(1000.0)
    return pd.DataFrame(data, index=pd.MultiIndex.from_tuples(idx, names=["date", "symbol"])).sort_index()


def _build_q(cfg):
    from photontest.advanced_strategy import AdvancedStrategy
    s = AdvancedStrategy(name="m", side="long", entry_setup="C > 0", exit_rule="0",
                         max_positions=1, qty_type="percent", quantity=cfg["q"])
    return [s], {"liquidate_on_end": True}


def _build_side(cfg):
    from photontest.advanced_strategy import AdvancedStrategy
    s = AdvancedStrategy(name="m", side=cfg["side"], entry_setup="C > 0", exit_rule="0",
                         max_positions=1, qty_type="percent", quantity=0.5)
    return [s], {"liquidate_on_end": True}


_FINAL_EQ = lambda m, r: r.get("final_equity")


def test_wfo_constant_optimum_picks_best_param_every_window():
    df = _df([100.0 + i for i in range(40)])  # monotonic uptrend
    res = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.5, 0.9]},
                                objective=_FINAL_EQ, n_windows=3, anchored=True)
    assert res.n_windows == 3
    assert len(res.param_history) == 3 and all(w.status == "ok" for w in res.windows)
    # bigger deployed fraction wins on an uptrend => every window picks q=0.9
    assert all(cfg["q"] == 0.9 for cfg in res.param_history)
    # stitched OOS curve is non-empty and grows
    assert len(res.oos_equity) > 0 and res.oos_equity[-1] > res.oos_equity[0]


def test_wfo_adapts_to_regime_switch():
    # up-trend then down-trend; rolling IS => later windows should flip the optimal side.
    closes = [100.0 + i for i in range(24)] + [123.0 - (i - 23) for i in range(24, 48)]
    df = _df(closes)
    res = walk_forward_optimize(_build_side, df, {"side": ["long", "short"]},
                                objective=_FINAL_EQ, n_windows=3, anchored=False)
    sides = [c["side"] for c in res.param_history]
    assert len(res.param_history) == 3
    assert sides[0] == "long" and sides[-1] == "short"   # adapts: long in up regime, short in down
    assert len(set(sides)) >= 2                            # genuinely re-optimized per window


def test_wfo_param_history_one_per_ok_window():
    df = _df([100.0 + i for i in range(30)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ, n_windows=2)
    assert len(res.param_history) == len([w for w in res.windows if w.status == "ok"]) == 2


def test_overlapping_wfo_retains_windows_but_suppresses_invalid_aggregates():
    df = _df([100.0 + i for i in range(36)])
    res = walk_forward_optimize(
        _build_q,
        df,
        {"q": [0.3, 0.9]},
        objective=_FINAL_EQ,
        in_sample_bars=18,
        oos_bars=6,
        step_bars=3,
        anchored=False,
        warmup_bars=3,
        capture_candidate_oos=True,
    )

    assert len(res.windows) == 5
    assert all(window.status == "ok" for window in res.windows)
    assert res.aggregate_status == "unavailable_overlapping_windows"
    assert "overlap" in res.aggregate_reason.lower()
    assert res.oos_equity == []
    assert res.oos_dates == []
    assert res.mean_wfe is not None
    assert res.candidate_oos_returns["status"] == "unavailable_overlapping_windows"
    assert res.candidate_oos_returns["matrix"] is None
    assert "overlap" in res.candidate_oos_returns["reason"].lower()
    serialized = serialize_wfo_result(res)
    assert serialized["interpretation"] == "independent_window_diagnostic"
    assert serialized["aggregate_status"] == "unavailable_overlapping_windows"
    assert serialized["oos_equity"] == []
    assert "oos_total_return" not in serialized


def test_non_overlapping_wfo_returns_hypothetical_chronological_index():
    df = _df([100.0 + i for i in range(36)])
    res = walk_forward_optimize(
        _build_q,
        df,
        {"q": [0.3, 0.9]},
        objective=_FINAL_EQ,
        in_sample_bars=18,
        oos_bars=6,
        step_bars=6,
        anchored=False,
        warmup_bars=3,
    )

    assert res.aggregate_status == "hypothetical_independent_window_index"
    assert res.oos_dates == sorted(res.oos_dates)
    assert len(res.oos_dates) == len(set(res.oos_dates))
    assert len(res.oos_equity) == len(res.oos_dates)
    serialized = serialize_wfo_result(res)
    assert serialized["oos_total_return"] == pytest.approx(
        res.oos_equity[-1] / res.aggregate_opening_equity - 1.0
    )


def test_wfo_reports_window_progress_and_stops_before_next_window():
    df = _df([100.0 + i for i in range(40)])
    cancel = {"requested": False}
    completed = []

    def on_window(window):
        completed.append(window.index)
        cancel["requested"] = True

    res = walk_forward_optimize(
        _build_q,
        df,
        {"q": [0.2, 0.5]},
        objective=_FINAL_EQ,
        n_windows=3,
        should_cancel=lambda: cancel["requested"],
        on_window_complete=on_window,
    )

    assert res.cancelled is True
    assert completed == [1]
    assert [window.index for window in res.windows] == [1]
    assert len(res.param_history) == 1


def test_wfo_validation_error_when_too_few_dates():
    df = _df([100.0 + i for i in range(5)])
    with pytest.raises(ValueError):
        walk_forward_optimize(_build_q, df, {"q": [0.5]}, objective=_FINAL_EQ, n_windows=5)


@pytest.mark.parametrize("anchored", [True, False])
@pytest.mark.parametrize("method", ["grid", "random"])
def test_wfo_resume_from_completed_prefix_matches_uninterrupted(anchored, method):
    df = _df([100.0 + i for i in range(48)])
    kwargs = dict(
        objective=_FINAL_EQ,
        method=method,
        seed=17,
        n_iter=2,
        n_windows=3,
        anchored=anchored,
        warmup_bars=4,
    )
    uninterrupted = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.5]}, **kwargs)
    observed = []
    resumed = walk_forward_optimize(
        _build_q,
        df,
        {"q": [0.2, 0.5]},
        resume=True,
        completed_windows=uninterrupted.windows[:1],
        on_window_complete=lambda window: observed.append(window.index),
        **kwargs,
    )

    assert observed == [2, 3]
    assert serialize_wfo_result(resumed) == serialize_wfo_result(uninterrupted)


def test_wfo_resume_rejects_non_prefix_and_incomplete_receipts():
    df = _df([100.0 + i for i in range(40)])
    kwargs = dict(objective=_FINAL_EQ, method="grid", n_windows=3, warmup_bars=4)
    completed = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.5]}, **kwargs)

    with pytest.raises(ValueError, match="contiguous prefix"):
        walk_forward_optimize(
            _build_q, df, {"q": [0.2, 0.5]}, resume=True,
            completed_windows=[completed.windows[1]], **kwargs,
        )
    with pytest.raises(ValueError, match="incomplete OOS evidence"):
        walk_forward_optimize(
            _build_q, df, {"q": [0.2, 0.5]}, resume=True,
            completed_windows=[replace(completed.windows[0], oos_dates=[])], **kwargs,
        )
    from photontest.research.walk_forward import wfo_window_receipt, wfo_window_from_receipt

    legacy_receipt = wfo_window_receipt(completed.windows[0])
    legacy_receipt.pop("oos_opening_equity")
    restored = wfo_window_from_receipt(legacy_receipt)
    assert restored.oos_equity == completed.windows[0].oos_equity
    assert restored.oos_opening_equity is None
    with pytest.raises(ValueError, match="rerun WFO without resume into a new output"):
        walk_forward_optimize(
            _build_q, df, {"q": [0.2, 0.5]}, resume=True,
            completed_windows=[restored], **kwargs,
        )


def test_wfo_resume_rejects_candidate_oos_and_adaptive_search():
    df = _df([100.0 + i for i in range(40)])
    with pytest.raises(ValueError, match="candidate-OOS"):
        walk_forward_optimize(
            _build_q, df, {"q": [0.2, 0.5]}, objective=_FINAL_EQ,
            resume=True, capture_candidate_oos=True,
        )
    with pytest.raises(ValueError, match="only grid"):
        walk_forward_optimize(
            _build_q, df, {"q": [0.2, 0.5]}, objective=_FINAL_EQ,
            resume=True, method="genetic",
        )


def test_wfo_bar_count_resume_matches_uninterrupted():
    df = _df([100.0 + i for i in range(60)])
    kwargs = dict(
        objective=_FINAL_EQ,
        method="random",
        seed=23,
        n_iter=2,
        anchored=False,
        in_sample_bars=20,
        oos_bars=10,
        step_bars=10,
        warmup_bars=5,
    )
    uninterrupted = walk_forward_optimize(_build_q, df, {"q": [0.2, 0.5]}, **kwargs)
    resumed = walk_forward_optimize(
        _build_q,
        df,
        {"q": [0.2, 0.5]},
        resume=True,
        completed_windows=uninterrupted.windows[:2],
        **kwargs,
    )

    assert resumed.windows_used == uninterrupted.windows_used
    assert serialize_wfo_result(resumed) == serialize_wfo_result(uninterrupted)
