"""WS3.4.c: TickSize (alias of fill_price_round_step) + RollCostBps named surfaces.

tick_size snaps the fill exactly like the landed fill_price_round_step. roll_cost_bps scales the
landed futures_roll_cost cash flow. Both default off => byte-identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def test_tick_size_aliases_fill_price_round_step():
    out = validate_photon_options({"tick_size": 0.05})
    assert out["fill_price_round_step"] == pytest.approx(0.05)
    # explicit fill_price_round_step wins if both supplied
    out2 = validate_photon_options({"tick_size": 0.05, "fill_price_round_step": 0.01})
    assert out2["fill_price_round_step"] == pytest.approx(0.01)


def test_rt_cased_TickSize_and_RollCostBps_normalize():
    # Codex finding: RT-cased spellings must normalize to snake-case (driver reads snake-case only).
    out = validate_photon_options({"TickSize": 0.05, "RollCostBps": 20000.0})
    assert out["fill_price_round_step"] == pytest.approx(0.05)
    assert out["roll_cost_bps"] == pytest.approx(20000.0)
    # snake-case wins if both supplied
    out2 = validate_photon_options({"TickSize": 0.05, "tick_size": 0.01,
                                    "RollCostBps": 99.0, "roll_cost_bps": 20000.0})
    assert out2["fill_price_round_step"] == pytest.approx(0.01)
    assert out2["roll_cost_bps"] == pytest.approx(20000.0)


def _run_tick(*, tick=None, raw=100.037):
    n, d = 1, 4
    px = np.full((d, n), raw, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry, "V": np.full((d, n), 1000.0)}

    class _S:
        name = "s"; max_positions = 1; side = "long"; qty_type = "shares"; quantity = 1.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e7)
    opts = {"liquidate_on_end": True}
    if tick is not None:
        opts["tick_size"] = tick
    st = run_simulation(p, selector_mode="realtest", options=opts)
    return float(st.trades[0][0]["entry_price"])


def test_tick_size_snaps_fill():
    assert _run_tick(tick=0.05, raw=100.037) == pytest.approx(100.05, abs=1e-9)


def _run_roll(*, roll_bps=None, side="long", bar_core="auto", unset=False):
    n, d = 1, 12
    px = np.full((d, n), 100.0, dtype=np.float64)
    entry = np.zeros((d, n), dtype=bool); entry[0, 0] = True
    roll = np.zeros((d, n)); roll[5, 0] = 0.4
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((d, n), dtype=bool), "entry": entry,
            "futures_roll_cost": roll, "roll_cost_policy": "apply",
            "roll_cost_source": "roll_cost_bps_fixture"}

    class _S:
        name = "s"; max_positions = 1; qty_type = "shares"; quantity = 100.0
        entry_setup = "entry"; setup_score = "1"; entry_limit = None; entry_stop = None; exit_rule = "0"
    _S.side = side
    p = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False}, initial_capital=1e6)
    opts = {"liquidate_on_end": True, "bar_core": bar_core}
    if roll_bps is not None or not unset:
        opts["roll_cost_bps"] = roll_bps
    return float(run_simulation(p, selector_mode="realtest", options=opts).equity_curves[-1, 0])


def test_roll_cost_bps_scales_roll_cash_flow():
    base = _run_roll(unset=True)                # landed matrix only: cost = 0.4*100 = $40
    doubled = _run_roll(roll_bps=20000.0)       # 20000 bps = 2.0x => cost = $80
    assert (base - doubled) == pytest.approx(40.0, abs=1e-6)  # extra $40 charged


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_roll_cost_bps_zero_switches_rolls_off_and_none_is_identity(bar_core):
    """ROLL-3: an unset or None roll_cost_bps is the identity scale (1x); an explicit 0 charges no
    roll cost; a positive value is bps (10000 == 1x)."""
    unset = _run_roll(unset=True, bar_core=bar_core)
    assert _run_roll(roll_bps=None, bar_core=bar_core) == unset
    assert _run_roll(roll_bps=10000.0, bar_core=bar_core) == pytest.approx(unset)
    off = _run_roll(roll_bps=0.0, bar_core=bar_core)
    assert off - unset == pytest.approx(40.0, abs=1e-6)  # the $40 roll charge is gone
    assert off == pytest.approx(1e6, abs=1e-6)  # flat prices: no other cost
    assert validate_photon_options({"roll_cost_bps": 0.0})["roll_cost_bps"] == 0.0
    assert validate_photon_options({}).get("roll_cost_bps") is None
