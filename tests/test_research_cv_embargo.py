"""P2.3: cross_validated_optimize must APPLY the embargo to the scored OOS folds.

The purged-K-fold helper embargoes serially-correlated bars *after* each test block, but the test
folds PARTITION every index (each tested once), so unless cross_validated_optimize excludes the
embargoed bars from the OOS fold caches, those bars still get scored — leaking serial correlation
from one fold's tail into the next fold's evaluation. These tests assert the embargoed indices are
genuinely excluded from the OOS evaluation folds.
"""
from __future__ import annotations

import pandas as pd

from photontest.research.cross_validation import purged_kfold_indices
from photontest.research.walk_forward import (
    _embargoed_oos_fold_indices,
    cross_validated_optimize,
)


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


def _embargo_zone(n: int, k: int, embargo_frac: float) -> set[int]:
    """The bars embargoed AFTER each test block (the serially-correlated gap)."""
    embargo = int(round(embargo_frac * n))
    zone: set[int] = set()
    for train, test in purged_kfold_indices(n, k, embargo_frac=embargo_frac):
        t1 = int(test[-1]) + 1
        zone |= set(range(t1, min(n, t1 + embargo)))
    return zone


def test_embargoed_indices_excluded_from_oos_folds():
    # 40 bars, 4 folds, embargo_frac=0.1 => 4 embargoed bars after each block.
    n, k, embargo_frac = 40, 4, 0.1
    folds = purged_kfold_indices(n, k, embargo_frac=embargo_frac)
    scored_oos = _embargoed_oos_fold_indices(folds, n, embargo_frac)

    # Every embargoed index must be absent from the OOS bars actually scored.
    embargo_zone = _embargo_zone(n, k, embargo_frac)
    assert embargo_zone, "test config should produce a non-empty embargo zone"
    all_scored = set()
    for s in scored_oos:
        all_scored |= set(int(i) for i in s)
    assert embargo_zone.isdisjoint(all_scored), (
        f"embargoed bars {sorted(embargo_zone)} leaked into the scored OOS folds"
    )

    # The scored OOS bars must be exactly the partition MINUS the embargo zone.
    full = set(range(n))
    assert all_scored == full - embargo_zone


def test_no_embargo_scores_full_partition():
    # embargo_frac=0 => every bar is scored exactly once (standard contiguous K-fold).
    n, k = 40, 4
    folds = purged_kfold_indices(n, k, embargo_frac=0.0)
    scored_oos = _embargoed_oos_fold_indices(folds, n, 0.0)
    all_scored = []
    for s in scored_oos:
        all_scored.extend(int(i) for i in s)
    assert sorted(all_scored) == list(range(n))


def test_cv_optimize_runs_with_embargo():
    # End-to-end: a positive embargo still yields a working optimization (folds non-empty, scored).
    df = _df([100.0 + i for i in range(48)])
    res = cross_validated_optimize(_build_q, df, {"q": [0.2, 0.9]},
                                   objective=_FINAL_EQ, n_splits=4, direction="max",
                                   embargo_frac=0.1)
    assert res.best_config is not None
    assert res.best_cv_score is not None
    # uptrend: bigger fraction still wins under embargo
    assert res.best_config["q"] == 0.9
