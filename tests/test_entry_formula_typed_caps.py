"""SetupSkip reads exposure-cap data items at the setup row on the reference loop.

A held 6000-share long in B keeps NetExp near 0.6 of equity. The cap alternates
between 0.5 and 2.0. A next-open entry must read the cap on its setup row t - 1;
reading the fill row flips every decision. PositionSum keeps the SetupSkip on
the runtime aggregate AST path, and >= prevents stripping it into an allocator guard.
"""
from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

import photontest.engine.run as run_module
from photontest import AdvancedStrategy

N_BARS = 10
CAP = np.where(np.arange(N_BARS) % 2 == 0, 0.5, 2.0)
SETUP_SKIP = "(PositionSum(side < 0, symbol) > 0) | (NetExp >= maxlongnetexposure)"
SETUP_ROW_ORACLE = [bar for bar in range(2, N_BARS) if CAP[bar - 1] >= 1.0]
FILL_ROW_ORACLE = [bar for bar in range(2, N_BARS) if CAP[bar] >= 1.0]


def _frame() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-02", periods=N_BARS)
    closes = np.where(np.arange(N_BARS) % 2 == 0, 11.0, 9.0)
    frame = pd.concat(
        pd.DataFrame(
            {"O": 10.0, "H": 12.0, "L": 8.0, "C": closes, "V": 1e6},
            index=pd.MultiIndex.from_product([dates, [symbol]], names=["date", "symbol"]),
        )
        for symbol in ("A", "B")
    ).sort_index()
    frame["maxlongnetexposure"] = np.repeat(CAP, 2)
    return frame

def _strategy(**overrides: Any) -> AdvancedStrategy:
    fields: dict[str, Any] = dict(
        side="long", entry_setup="C > 0", entry_time="next_open",
        exit_rule="BarsHeld >= 1", exit_time="next_open",
        qty_type="shares", quantity=1, max_positions=1,
    )
    fields.update(overrides)
    return AdvancedStrategy(**fields)


def test_loop_setup_skip_reads_exposure_cap_at_setup_row(monkeypatch) -> None:
    assert SETUP_ROW_ORACLE != FILL_ROW_ORACLE
    compiled: list[Any] = []
    real_simulation = run_module.run_simulation

    def simulation(portfolio, **kwargs):
        compiled.append(portfolio)
        state = real_simulation(portfolio, **kwargs)
        assert state.core_path is None, state.core_path
        return state

    monkeypatch.setattr(run_module, "run_simulation", simulation)

    hold = _strategy(name="hold", symbols=["B"], quantity=6000, exit_rule="False")
    q = _strategy(name="q", symbols=["A"], setup_skip=SETUP_SKIP)
    options = dict(
        liquidate_on_end=True, bar_core="off",
        selector_mode="realtest", allocator_mode="realtest",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = run_module.run_backtest([hold, q], _frame(), 100_000.0, options)

    compiled_q = compiled[0].strategies[1]
    assert compiled_q.setup_skip_allocator_guards == ()
    assert compiled_q.setup_skip_fallback_ast is not None

    entries = {
        item["strategy_name"]: [int(trade["entry_date"]) for trade in item["trades"]]
        for item in result
        if item.get("strategy_name") != "PORTFOLIO"
    }
    assert entries["hold"] == [1]
    assert [bar for bar in entries["q"] if bar >= 2] == SETUP_ROW_ORACLE, entries["q"]
