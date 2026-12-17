"""Canonical group input and compiler topology tests for the R-c group path."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.rts_import import import_rts


def _strategies() -> list[object]:
    class A:
        name = "A"
        side = "long"
        max_positions = 2
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry_a"
        setup_score = "1"
        entry_limit = None
        entry_stop = None
        exit_rule = "0"

    class B(A):
        name = "B"
        entry_setup = "entry_b"

    return [A(), B()]


def test_compiler_normalizes_members_once_and_reuses_one_group_membership_matrix() -> (
    None
):
    matrices = {
        "O": np.ones((2, 1), dtype=np.float64),
        "H": np.ones((2, 1), dtype=np.float64),
        "L": np.ones((2, 1), dtype=np.float64),
        "C": np.ones((2, 1), dtype=np.float64),
        "entry_a": np.array([[True], [False]], dtype=bool),
        "entry_b": np.array([[True], [False]], dtype=bool),
        "is_in_universe": np.ones((2, 1), dtype=bool),
    }
    options = {
        "allocator_mode": "realtest",
        "selector_mode": "realtest",
        "rt_group_caps": True,
        "stats_groups": {
            "combined": {
                "members": ["A", "B"],
                "max_same_symbol": 2,
                "max_positions": 2,
            }
        },
    }
    original = deepcopy(options)
    portfolio = compile_portfolio(
        _strategies(),
        matrices,
        options=options,
        initial_capital=1000.0,
    )
    assert options == original
    assert portfolio.stats_group_members is not None
    assert portfolio.stats_group_cap_members is portfolio.stats_group_members
    assert portfolio.stats_group_members.tolist() == [[True, True]]
    assert portfolio.stats_group_max_same_symbol.tolist() == [2]
    assert portfolio.stats_group_cap_values is not None
    assert (
        portfolio.stats_group_cap_values.shape[0]
        == portfolio.stats_group_members.shape[0]
    )


