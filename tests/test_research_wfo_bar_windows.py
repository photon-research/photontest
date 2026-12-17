"""P2.9: the core WFO honors EXPLICIT bar-count windows (in_sample_bars/oos_bars/step_bars).

Before P2.9 the core only equal-split the timeline into ``n_windows`` contiguous OOS blocks; the
GUI's RealTest-style in/oos bar counts were silently dropped. These tests prove that when bar counts
are supplied the windows are sized by those counts (RealTest-style: anchored expands IS from 0,
rolling slides a fixed in_sample_bars window, OOS steps by step_bars defaulting to oos_bars) AND the
exact windows the run used are persisted on the result so a caller can SEE them. With no bar counts
the legacy ``n_windows`` split is unchanged.
"""
from __future__ import annotations

import pandas as pd
import pytest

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


_FINAL_EQ = lambda m, r: r.get("final_equity")


def test_bar_count_windows_size_by_counts_and_persist_used_windows():
    # 60 bars, in_sample_bars=20, oos_bars=10, step_bars=10 (non-overlapping OOS, anchored).
    # offsets where 20+10+offset <= 60: offset = 0, 10, 20, 30 => 4 windows.
    df = _df([100.0 + i for i in range(60)])
    res = walk_forward_optimize(
        _build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ,
        in_sample_bars=20, oos_bars=10, step_bars=10, anchored=True,
    )
    assert res.n_windows == 4
    # the EXACT windows used are persisted (index ranges into the unique-date timeline).
    used = res.windows_used
    assert used is not None and len(used) == 4
    # anchored IS always starts at index 0; OOS immediately follows IS and is oos_bars wide.
    for w in used:
        assert w["is_idx"][0] == 0
        assert w["oos_idx"][0] == w["is_idx"][1] + 1
        assert w["oos_idx"][1] - w["oos_idx"][0] + 1 == 10
    # OOS blocks step by step_bars => starts at 20, 30, 40, 50.
    assert [w["oos_idx"][0] for w in used] == [20, 30, 40, 50]


def test_bar_count_windows_rolling_slides_is_window():
    df = _df([100.0 + i for i in range(60)])
    res = walk_forward_optimize(
        _build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ,
        in_sample_bars=20, oos_bars=10, step_bars=10, anchored=False,
    )
    used = res.windows_used
    # rolling: IS start slides forward by step_bars each window.
    assert [w["is_idx"][0] for w in used] == [0, 10, 20, 30]
    # fixed in_sample_bars-wide IS window.
    for w in used:
        assert w["is_idx"][1] - w["is_idx"][0] + 1 == 20


def test_step_bars_defaults_to_oos_bars():
    df = _df([100.0 + i for i in range(60)])
    res = walk_forward_optimize(
        _build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ,
        in_sample_bars=20, oos_bars=10, anchored=True,  # step_bars omitted
    )
    # default step == oos_bars (10) => same 4 non-overlapping windows as explicit step_bars=10.
    assert [w["oos_idx"][0] for w in res.windows_used] == [20, 30, 40, 50]


def test_no_bar_counts_uses_legacy_n_windows_split_and_no_windows_used_metadata_change():
    # When no bar counts are supplied the legacy equal-split is unchanged (regression guard).
    df = _df([100.0 + i for i in range(40)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ, n_windows=3)
    assert res.n_windows == 3
    # windows_used still reflects the equal-split windows actually used (3 OOS blocks).
    assert res.windows_used is not None and len(res.windows_used) == 3


def test_bar_count_windows_too_few_dates_raises():
    df = _df([100.0 + i for i in range(15)])
    with pytest.raises(ValueError):
        walk_forward_optimize(
            _build_q, df, {"q": [0.5]}, objective=_FINAL_EQ,
            in_sample_bars=20, oos_bars=10,
        )
