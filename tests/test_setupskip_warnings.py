"""SetupSkip warning payloads (SSG-7, SSG-9)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation


def _mats(d, n, **extra):
    c = np.full((d, n), 10.0)
    return {"O": c, "H": c + 1, "L": c - 1, "C": c, "V": np.full((d, n), 1e6),
            "is_in_universe": np.ones((d, n), dtype=bool), **extra}


@pytest.mark.parametrize("n", [10, 70])
@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("selector", ["sequential", "realtest"])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf], ids=["missing", "inf", "neg_inf"])
def test_batch_setup_skip_snapshot_warns_like_the_per_candidate_path(n, bar_core, selector, value):
    # SSG-7 / CMP-05: both sides of the batch threshold silently skip missing values.
    # Infinities warn once in the snapshot, and again in RealTest's live allocation.
    q = np.zeros((3, n))
    q[0, 3] = value

    class S:
        name = "s"; side = "long"; max_positions = 100; qty_type = "shares"; quantity = 1.0
        entry_setup = "O > 0"; setup_score = "1"; setup_skip = "q + NetExp"
        entry_limit = None; entry_stop = None; exit_rule = "false"

    p = compile_portfolio([S()], _mats(3, n, q=q), options={"use_prev_bar_for_entries": False},
                          initial_capital=1e6)
    p.symbols = [f"SYM{j}" for j in range(n)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = run_simulation(p, selector_mode=selector, options={"bar_core": bar_core})
    count = 0 if np.isnan(value) else (2 if selector == "realtest" else 1)
    assert [(w["handler"], w["symbol"], w["bar"]) for w in st.runtime_warnings] == [
        ("setup_skip_eval", "SYM3", 0)
    ] * count
    assert len(caught) == count
    # Warning policy must not change the snapshot's skip or subsequent fill decisions.
    assert np.flatnonzero(st.active[0]).tolist() == ([0] if selector == "sequential" else [])
    assert not st.trades[0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["missing", "inf"])
def test_entry_skip_missing_is_silent_and_infinity_still_warns(bar_core, value):
    class S:
        name = "s"; side = "long"; max_positions = 1; qty_type = "shares"; quantity = 1.0
        entry_setup = "O > 0"; setup_score = "1"; entry_skip = "q"
        entry_limit = None; entry_stop = None; exit_rule = "false"

    p = compile_portfolio([S()], _mats(3, 1, q=np.full((3, 1), value)),
                          options={"use_prev_bar_for_entries": False}, initial_capital=1000.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = run_simulation(p, selector_mode="realtest", options={"bar_core": bar_core})
    assert not st.active.any()
    assert not st.trades[0]
    if np.isnan(value):
        assert st.runtime_warnings == []
        assert caught == []
    else:
        assert st.runtime_warnings
        assert {w["handler"] for w in st.runtime_warnings} == {"entry_skip_eval"}
        assert caught


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("n", [1, 2])
def test_exposure_cap_warning_names_no_symbol(n, bar_core):
    # SSG-9: the invalid-cap warning named the symbol only in a one-symbol portfolio; the
    # cap is the portfolio's, so it names none.
    cap = np.ones((4, n))
    cap[1, :] = np.nan

    class S:
        name = "s"; side = "long"; max_positions = 5; qty_type = "shares"; quantity = 1.0
        entry_setup = "O > 0"; setup_score = "1"; setup_skip = "NetExp > maxlongnetexposure"
        entry_limit = None; entry_stop = None; exit_rule = "false"

    options = {"use_prev_bar_for_entries": False, "exposure_mode": "weight", "selector_mode": "realtest"}
    p = compile_portfolio([S()], _mats(4, n, maxlongnetexposure=cap), options=options, initial_capital=1000.0)
    p.symbols = [f"S{k}" for k in range(n)]
    with pytest.warns(UserWarning):
        st = run_simulation(p, selector_mode="realtest", options={
            "bar_core": bar_core, "allocator_mode": "realtest", "exposure_mode": "weight"})
    assert [(w["handler"], w["symbol"], w["bar"]) for w in st.runtime_warnings] == [
        ("exposure_cap_value", None, 1)
    ]
