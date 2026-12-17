"""A gated runtime setup must clear yesterday's signal before SetupSum reads it."""
from __future__ import annotations

import pandas as pd

from photontest import AdvancedStrategy
from photontest.engine.core.harness import run_parity
from photontest.engine.state_digest import state_digest
from tests.test_core_handoff import _run


def _rotating_signal_case():
    dates = pd.bdate_range("2025-01-06", periods=8)
    frame = pd.DataFrame(
        {"O": 10.0, "H": 11.0, "L": 9.0, "C": 10.0, "V": 1000.0,
         "gate": 0.0},
        index=pd.MultiIndex.from_product([dates, ["A", "B"]], names=["date", "symbol"]),
    )
    frame.loc[(dates[1], "A"), "gate"] = 1.0
    frame.loc[(dates[2], "B"), "gate"] = 1.0
    strategy = AdvancedStrategy(
        name="rotating", side="long", entry_setup="gate and Extern(@rotating, Shares = 0)",
        setup_score="1", max_setups="2 - SetupSum(1)", max_positions=2,
        qty_type="shares", quantity=1.0, entry_time="next_open", exit_rule="False",
    )
    options = {
        "allocator_mode": "realtest", "selector_mode": "realtest",
        "rt_selection_mode": "default", "liquidate_on_end": True,
        "commission_fixed": 0.0, "slippage_bps": 0.0,
    }
    # Exactly one setup on each signal bar gives MaxSetups=1. A stale A on B's
    # bar instead gives zero, which blocks B under RealTest selection.
    return [strategy], frame, options, 1000.0


def test_sparse_runtime_setup_setupsum_matches_loop():
    report = run_parity(_rotating_signal_case, rewind_splits=2)
    assert report.mismatch is None, report.mismatch
    assert report.loop_error is None, report.loop_error
    assert report.trades == 2
    assert report.details["rewind_splits"] == 3


def test_sparse_runtime_setup_resume_matches_uninterrupted():
    full, info = _run(_rotating_signal_case, "auto")
    assert info["path"] == "core", info["path"]
    # next_open uses the prior bar's static gate: row 3 consumes B's signal.
    # Resume immediately before that row with fresh runtime scratch, after A
    # was true in the uninterrupted run's scratch on row 2.
    snapshots = []
    _run(_rotating_signal_case, "auto", snapshot_row=3, snapshot_sink=snapshots.append)
    assert len(snapshots) == 1
    resumed, info = _run(_rotating_signal_case, "auto", resume=snapshots[0])
    assert info["path"] == "core", info["path"]
    assert state_digest(resumed) == state_digest(full)
