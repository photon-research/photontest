from __future__ import annotations

from pathlib import Path

import numpy as np

from photontest.engine.compiler import compile_portfolio
from photontest.engine.driver import run_simulation
from photontest.rts_import import import_rts


def test_rts_import_resolves_authored_max_positions_expression(tmp_path: Path) -> None:
    rts = """
Parameters:
    pool_size: 20

Library:
    slot_scale: (2 + (pool_size / 80)) / 3
    fixed_max_positions: 3

Strategy: UsesMultiplier
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: C < ma_20
    MaxPositions: round(8 * slot_scale, 0)
    QtyType: Percent
    Quantity: 10

Strategy: Fixed
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: C < ma_20
    MaxPositions: fixed_max_positions
    QtyType: Percent
    Quantity: 10
"""
    path = tmp_path / "resolved_max_positions.rts"
    path.write_text(rts, encoding="utf-8")

    cfg, notes = import_rts(path)

    by_name = {strategy["name"]: strategy for strategy in cfg["strategies"]}
    assert by_name["UsesMultiplier"]["max_positions"] == 6
    assert by_name["Fixed"]["max_positions"] == 3
    assert not any("Could not safely resolve MaxPositions" in note.message for note in notes)


def test_rts_import_reports_unresolved_runtime_max_positions_expression(tmp_path: Path) -> None:
    rts = """
Library:
    slot_scale: if(C > O, 2, 1)

Strategy: Runtime
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: C < ma_20
    MaxPositions: round(8 * slot_scale, 0)
    QtyType: Percent
    Quantity: 10
"""
    path = tmp_path / "runtime_max_positions.rts"
    path.write_text(rts, encoding="utf-8")

    cfg, notes = import_rts(path)

    assert cfg["strategies"][0]["max_positions"] == 2_147_483_647
    assert any("Could not safely resolve MaxPositions" in note.message for note in notes)


def test_driver_preserves_authored_max_positions_capacity() -> None:
    class Strategy:
        name = "resolved"
        side = "long"
        max_positions = 5
        max_setups = None
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        exit_rule = "bars_held >= 100"
        setup_score = "1"

    days = 6
    symbols = 5
    prices = np.full((days, symbols), 10.0, dtype=np.float64)
    entry = np.zeros((days, symbols), dtype=bool)
    entry[0, :] = True
    matrices = {
        "O": prices,
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "entry": entry,
        "is_in_universe": np.ones((days, symbols), dtype=bool),
        "max_positions_multiplier": np.full((days, symbols), 0.4, dtype=np.float64),
    }

    portfolio = compile_portfolio(
        [Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={"slippage_bps": 0.0, "fee_bps": 0.0},
    )

    assert int(np.count_nonzero(state.active[0])) == 5


def test_driver_preserves_authored_max_positions_in_rts_library_mode() -> None:
    class Strategy:
        name = "fixed"
        side = "long"
        max_positions = 3
        max_setups = None
        qty_type = "shares"
        quantity = 1.0
        entry_setup = "entry"
        exit_rule = "bars_held >= 100"
        setup_score = "1"

    days = 6
    symbols = 3
    prices = np.full((days, symbols), 10.0, dtype=np.float64)
    entry = np.zeros((days, symbols), dtype=bool)
    entry[0, :] = True
    matrices = {
        "O": prices,
        "H": prices.copy(),
        "L": prices.copy(),
        "C": prices.copy(),
        "entry": entry,
        "is_in_universe": np.ones((days, symbols), dtype=bool),
        "max_positions_multiplier": np.full((days, symbols), 0.4, dtype=np.float64),
    }

    portfolio = compile_portfolio(
        [Strategy()],
        matrices,
        options={"use_prev_bar_for_entries": False},
        initial_capital=100_000.0,
    )
    state = run_simulation(
        portfolio,
        selector_mode="sequential",
        options={
            "slippage_bps": 0.0,
            "fee_bps": 0.0,
            "use_library_data_block": True,
        },
    )

    assert int(np.count_nonzero(state.active[0])) == 3
