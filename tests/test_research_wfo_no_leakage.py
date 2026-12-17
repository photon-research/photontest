"""P2.6: WFO OOS-never-in-IS leakage property guard.

A walk-forward window must never score an out-of-sample (OOS) index that also appears in the
in-sample (IS) window its parameters were chosen on — otherwise the reported OOS performance
includes data the parameters saw, which is leakage.

``walk_forward_optimize`` splits the timeline into ``n_windows + 1`` contiguous segments via
``np.array_split(np.arange(T), n_windows + 1)``; for window ``i`` (1-based) the scored OOS positions
are ``segs[i]`` and the IS positions are all prior segments (anchored) or just ``segs[i-1]``
(rolling). This file pins two invariants:

  1. Pure-split property (across MANY generated ``(T, n_windows, anchored)`` configs): the IS and OOS
     position sets are disjoint AND strictly time-ordered (every IS index < every OOS index — so the
     IS window can never contain an OOS bar, and no future bar leaks back into IS either).
  2. End-to-end guard (a few real WFO runs): for every OK window, no scored OOS date falls within the
     persisted ``[is_date_range[0], is_date_range[1]]`` span.

The implementation is currently leak-free, so this is a GREEN regression guard (a future split-logic
regression that overlapped IS/OOS would turn it RED).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.research.walk_forward import walk_forward_optimize


def _split_windows(T: int, n_windows: int, anchored: bool):
    """Replicate EXACTLY the IS/OOS position split that ``walk_forward_optimize`` performs, so the
    property test pins the real split logic (same ``np.array_split`` + segment assignment). Yields
    ``(index, is_positions, oos_positions)`` for windows 1..n_windows."""
    segs = [list(s) for s in np.array_split(np.arange(T), n_windows + 1)]
    for i in range(1, n_windows + 1):
        oos_pos = list(segs[i])
        is_pos = ([p for seg in segs[:i] for p in seg] if anchored else list(segs[i - 1]))
        yield i, is_pos, oos_pos


# --- generated window configs: every (T, n_windows) where T >= (n_windows+1)*2 (the source's own
# minimum), in both anchored and rolling modes. This is the "generated window configs" the property
# must hold across. ---
def _valid_configs():
    cfgs = []
    for n_windows in range(1, 9):
        min_T = (n_windows + 1) * 2
        for T in range(min_T, min_T + 14):
            for anchored in (True, False):
                cfgs.append((T, n_windows, anchored))
    return cfgs


@pytest.mark.parametrize("T,n_windows,anchored", _valid_configs())
def test_wfo_oos_never_in_is_window_property(T, n_windows, anchored):
    """For every generated window config and every window, the scored OOS positions are disjoint from
    the IS positions AND every IS index precedes every OOS index (no IS/OOS overlap, no lookahead)."""
    saw_window = False
    for idx, is_pos, oos_pos in _split_windows(T, n_windows, anchored):
        saw_window = True
        is_set, oos_set = set(is_pos), set(oos_pos)
        assert oos_pos, f"window {idx} produced an empty OOS block (T={T}, n_windows={n_windows})"
        assert is_pos, f"window {idx} produced an empty IS block (T={T}, n_windows={n_windows})"
        # core invariant: no scored OOS index appears in the IS window it was selected on.
        leaked = is_set & oos_set
        assert not leaked, (
            f"LEAK: window {idx} OOS indices {sorted(leaked)} also appear in its IS window "
            f"(T={T}, n_windows={n_windows}, anchored={anchored})"
        )
        # stronger: IS is entirely in the past of OOS (no future bar leaks back into IS either).
        assert max(is_pos) < min(oos_pos), (
            f"LOOKAHEAD: window {idx} IS reaches index {max(is_pos)} >= OOS start {min(oos_pos)} "
            f"(T={T}, n_windows={n_windows}, anchored={anchored})"
        )
    assert saw_window, f"no windows generated for T={T}, n_windows={n_windows}"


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


@pytest.mark.parametrize("n_windows,anchored", [(2, True), (3, True), (3, False), (4, True)])
def test_wfo_persisted_is_range_never_contains_an_oos_date(n_windows, anchored):
    """End-to-end binding to the REAL run: across several real WFO runs, no OK window's scored OOS
    dates fall within its persisted IS date range ``[is_date_range[0], is_date_range[1]]``."""
    df = _df([100.0 + i for i in range(48)])
    res = walk_forward_optimize(_build_q, df, {"q": [0.3, 0.9]}, objective=_FINAL_EQ,
                                n_windows=n_windows, anchored=anchored)
    ok = [w for w in res.windows if w.status == "ok"]
    assert ok, f"expected at least one OK window (n_windows={n_windows}, anchored={anchored})"
    for w in ok:
        is_lo, is_hi = w.is_date_range
        oos_lo, oos_hi = w.oos_date_range
        # the persisted IS span must end strictly before the OOS span begins.
        assert is_hi < oos_lo, (
            f"window {w.index} IS span [{is_lo}, {is_hi}] overlaps OOS start {oos_lo} "
            f"(n_windows={n_windows}, anchored={anchored})"
        )
        # and every scored OOS date must sit outside the IS span.
        for d in w.oos_dates:
            assert not (is_lo <= d <= is_hi), (
                f"LEAK: window {w.index} scored OOS date {d} lies inside its IS range "
                f"[{is_lo}, {is_hi}] (n_windows={n_windows}, anchored={anchored})"
            )
