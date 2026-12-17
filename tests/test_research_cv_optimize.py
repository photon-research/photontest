"""P3-D5: cross-validated optimization (purged K-fold as optimizer eval mode)."""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.research.walk_forward import cross_validated_optimize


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


def test_cv_optimize_picks_robust_config():
    df = _df([100.0 + i for i in range(48)])  # uptrend across all folds
    res = cross_validated_optimize(_build_q, df, {"q": [0.2, 0.5, 0.9]},
                                   objective=_FINAL_EQ, n_splits=4, direction="max")
    assert res.n_splits == 4
    assert res.best_config["q"] == 0.9          # bigger fraction wins every fold => best CV score
    assert res.best_cv_score is not None
    # every config scored on all 4 folds
    assert all(s.n_folds_scored == 4 for s in res.scored)


def test_cv_score_is_mean_of_folds():
    df = _df([100.0 + i for i in range(40)])
    res = cross_validated_optimize(_build_q, df, {"q": [0.5]}, objective=_FINAL_EQ, n_splits=4)
    s = res.scored[0]
    assert s.cv_score == pytest.approx(sum(s.fold_scores) / len(s.fold_scores))


def test_cv_optimize_direction_min():
    df = _df([100.0 + i for i in range(40)])
    res = cross_validated_optimize(_build_q, df, {"q": [0.2, 0.9]},
                                   objective=_FINAL_EQ, n_splits=4, direction="min")
    assert res.best_config["q"] == 0.2  # smallest gain on an uptrend
