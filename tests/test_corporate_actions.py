"""P4-B5: corporate-action validation + PIT matrix builder."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.data_sources.corporate_actions import (
    normalize_corporate_actions, build_action_matrices,
)


def test_normalize_drops_invalid_and_dedups():
    df = pd.DataFrame([
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "split", "value": 2.0},
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "split", "value": 2.0},   # dup
        {"date": "2024-01-03", "symbol": "AAA", "action_type": "dividend", "value": 0.5},
        {"date": "2024-01-04", "symbol": "AAA", "action_type": "split", "value": 0.0},    # bad ratio
        {"date": "2024-01-05", "symbol": "AAA", "action_type": "dividend", "value": -1.0},  # bad div
        {"date": "bad", "symbol": "AAA", "action_type": "split", "value": 2.0},            # bad date
        {"date": "2024-01-06", "symbol": "AAA", "action_type": "merger", "value": 1.0},    # bad type
    ])
    clean, rep = normalize_corporate_actions(df)
    assert rep.n_in == 7 and rep.n_out == 2  # the 2.0 split (deduped) + the 0.5 dividend
    assert rep.n_dropped == 5
    assert set(clean["action_type"]) == {"split", "dividend"}
    assert len(rep.warnings) >= 2


def test_normalize_missing_columns_raises():
    with pytest.raises(ValueError):
        normalize_corporate_actions(pd.DataFrame([{"date": "2024-01-01", "symbol": "AAA"}]))


def test_normalize_empty():
    clean, rep = normalize_corporate_actions(pd.DataFrame())
    assert rep.n_in == 0 and rep.n_out == 0 and clean.empty


def test_build_matrices_pit_placement_and_defaults():
    clean, _ = normalize_corporate_actions(pd.DataFrame([
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "split", "value": 2.0},
        {"date": "2024-01-03", "symbol": "BBB", "action_type": "dividend", "value": 0.5},
    ]))
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    mats = build_action_matrices(clean, dates, ["AAA", "BBB"])
    split, div = mats["split_ratio"], mats["dividend"]
    assert split.shape == (4, 2) and div.shape == (4, 2)
    # split placed at (2024-01-02, AAA); everything else default 1.0
    assert split[1, 0] == 2.0
    assert (np.delete(split.flatten(), 1 * 2 + 0) == 1.0).all()
    # dividend placed at (2024-01-03, BBB); else 0.0
    assert div[2, 1] == 0.5 and div.sum() == 0.5


def test_build_matrices_no_double_count_splits_multiply_divs_sum():
    # multiple same-(date,symbol) actions: splits MULTIPLY, dividends SUM (distinct values so not deduped)
    clean, _ = normalize_corporate_actions(pd.DataFrame([
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "split", "value": 2.0},
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "split", "value": 3.0},
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "dividend", "value": 0.4},
        {"date": "2024-01-02", "symbol": "AAA", "action_type": "dividend", "value": 0.1},
    ]))
    mats = build_action_matrices(clean, pd.date_range("2024-01-01", periods=3, freq="D"), ["AAA"])
    assert mats["split_ratio"][1, 0] == pytest.approx(6.0)    # 2 * 3
    assert mats["dividend"][1, 0] == pytest.approx(0.5)       # 0.4 + 0.1


def test_build_matrices_ignores_out_of_grid_actions():
    clean, _ = normalize_corporate_actions(pd.DataFrame([
        {"date": "2099-01-01", "symbol": "AAA", "action_type": "split", "value": 2.0},  # date off-grid
        {"date": "2024-01-02", "symbol": "ZZZ", "action_type": "split", "value": 2.0},  # symbol off-grid
    ]))
    mats = build_action_matrices(clean, pd.date_range("2024-01-01", periods=3, freq="D"), ["AAA"])
    assert (mats["split_ratio"] == 1.0).all() and (mats["dividend"] == 0.0).all()
