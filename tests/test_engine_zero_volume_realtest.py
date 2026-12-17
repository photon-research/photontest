from __future__ import annotations

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.engine.options import validate_photon_options


def _strategy(*, exit_rule: str = "exit"):
    return type(
        "_S",
        (),
        {
            "name": "s",
            "side": "long",
            "max_positions": 1,
            "qty_type": "shares",
            "quantity": 1.0,
            "entry_setup": "entry",
            "setup_score": "1",
            "entry_limit": None,
            "entry_stop": None,
            "exit_rule": exit_rule,
        },
    )()


def _run(mats: dict[str, np.ndarray], *, rt_skip_zero_volume_fills: bool):
    p = compile_portfolio(
        [_strategy()],
        mats,
        options={"use_prev_bar_for_entries": False},
        initial_capital=10000.0,
    )
    return run_simulation(
        p,
        selector_mode="realtest",
        options={
            # R3: zero-volume coverage preserves its original same-close exit attempts.
            "exit_time": "this_close",
            "liquidate_on_end": True,
            "rt_skip_zero_volume_fills": rt_skip_zero_volume_fills,
        },
    )


def test_rt_skip_zero_volume_fills_blocks_normal_entry_fill() -> None:
    px = np.full((3, 1), 100.0, dtype=np.float64)
    entry = np.zeros((3, 1), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((3, 1), dtype=bool)
    mats = {
        "O": px.copy(),
        "H": px.copy(),
        "L": px.copy(),
        "C": px.copy(),
        "V": np.asarray([[0.0], [1000.0], [1000.0]], dtype=np.float64),
        "is_in_universe": np.ones((3, 1), dtype=bool),
        "entry": entry,
        "exit": exit_,
    }

    off = _run(mats, rt_skip_zero_volume_fills=False)
    on = _run(mats, rt_skip_zero_volume_fills=True)

    assert len(off.trades[0]) == 1
    assert len(on.trades[0]) == 0


def test_rt_skip_zero_volume_fills_blocks_normal_exit_but_allows_eod_liquidation() -> None:
    o = np.asarray([[100.0], [150.0], [160.0], [170.0]], dtype=np.float64)
    h = o.copy()
    l = o.copy()
    c = o.copy()
    entry = np.zeros((4, 1), dtype=bool)
    entry[0, 0] = True
    exit_ = np.zeros((4, 1), dtype=bool)
    exit_[1:, 0] = True
    mats = {
        "O": o,
        "H": h,
        "L": l,
        "C": c,
        "V": np.asarray([[1000.0], [0.0], [0.0], [0.0]], dtype=np.float64),
        "is_in_universe": np.ones((4, 1), dtype=bool),
        "entry": entry,
        "exit": exit_,
    }

    off = _run(mats, rt_skip_zero_volume_fills=False)
    on = _run(mats, rt_skip_zero_volume_fills=True)

    assert len(off.trades[0]) == 1
    assert off.trades[0][0]["exit_date"] == 1
    assert off.trades[0][0]["exit_kind"] == "market"
    assert len(on.trades[0]) == 1
    assert on.trades[0][0]["exit_date"] == 3
    assert on.trades[0][0]["exit_kind"] == "eod"
    assert on.trades[0][0]["raw_exit_price"] == 170.0


def test_validate_photon_options_accepts_rt_skip_zero_volume_fills() -> None:
    out = validate_photon_options(
        {"engine": "photon", "rt_skip_zero_volume_fills": True},
        strict=True,
    )

    assert out["rt_skip_zero_volume_fills"] is True
