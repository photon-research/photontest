"""WS3.3.c: named impact-model library (linear / sqrt participation impact), pluggable.

Pure functions return EXTRA slippage in bps as a function of (shares, bar_volume, coef). Inert when
volume<=0 or non-finite (no impact added). Default "none" => byte-identical at the engine level.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.impact_models import impact_bps, IMPACT_MODELS


def test_none_is_zero():
    assert impact_bps("none", shares=100.0, bar_volume=1000.0, coef=1.0) == 0.0


def test_linear_scales_with_participation():
    # linear: coef * (|shares|/volume) * 1e4 bps ; 100/1000 = 0.1 participation, coef 1 => 1000 bps
    assert impact_bps("linear", shares=100.0, bar_volume=1000.0, coef=1.0) == pytest.approx(1000.0)
    # doubling participation doubles impact
    assert impact_bps("linear", shares=200.0, bar_volume=1000.0, coef=1.0) == pytest.approx(2000.0)


def test_sqrt_is_concave():
    # sqrt: coef * sqrt(|shares|/volume) * 1e4 ; participation 0.1 => sqrt(0.1)*1e4 ~ 3162 bps
    assert impact_bps("sqrt", shares=100.0, bar_volume=1000.0, coef=1.0) == pytest.approx(np.sqrt(0.1) * 1e4)
    # 4x participation => 2x sqrt-impact (concave)
    lo = impact_bps("sqrt", shares=100.0, bar_volume=1000.0, coef=1.0)
    hi = impact_bps("sqrt", shares=400.0, bar_volume=1000.0, coef=1.0)
    assert hi == pytest.approx(lo * 2.0)


def test_inert_on_bad_volume():
    for v in (0.0, -1.0, float("nan"), float("inf")):
        assert impact_bps("linear", shares=100.0, bar_volume=v, coef=1.0) == 0.0
        assert impact_bps("sqrt", shares=100.0, bar_volume=v, coef=1.0) == 0.0


def test_registry_lists_models():
    assert set(IMPACT_MODELS) >= {"none", "linear", "sqrt"}


def test_unknown_model_is_none():
    assert impact_bps("bogus", shares=100.0, bar_volume=1000.0, coef=1.0) == 0.0


def test_engine_off_is_byte_identical():
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation
    n, d = 1, 4
    px = np.full((d, n), 100.0); entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 1000.0)}

    class _S:
        name = "s"; max_positions = 1; side = "long"; qty_type = "shares"; quantity = 10.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    on = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True, "impact_model": "none"})
    bare = run_simulation(p, selector_mode="realtest", options={"liquidate_on_end": True})
    np.testing.assert_array_equal(on.equity_curves, bare.equity_curves)
    lin = run_simulation(p, selector_mode="realtest",
                         options={"liquidate_on_end": True, "impact_model": "linear", "impact_model_coef": 1.0})
    # with impact ON, a buy costs more => final equity strictly lower than impact-off
    assert float(lin.equity_curves[-1, 0]) < float(on.equity_curves[-1, 0])
