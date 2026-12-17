"""Maintenance state reaches native backtest results on the loop and core."""
from __future__ import annotations

from dataclasses import asdict
import json

import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
import photontest.engine.run as run_module


def _run(monkeypatch, *, bar_core, closes, mode="warn_only", extra=None, multi=False, side="long"):
    states = []
    simulate = run_module.run_simulation

    def capture(*args, **kwargs):
        state = simulate(*args, **kwargs)
        states.append(state)
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    data = pd.DataFrame(
        {key: closes for key in ("O", "H", "L", "C")},
        index=pd.MultiIndex.from_product(
            [pd.date_range("2020-01-01", periods=len(closes)), ["AAA"]],
            names=["date", "symbol"],
        ),
    )
    data["V"] = 1.0
    strategy = AdvancedStrategy(
        name="s", side=side, entry_setup="BarNum = 1", exit_rule="0",
        max_positions=1, qty_type="shares", quantity=10.0,
    )
    strategies = strategy
    if multi:
        strategies = [strategy, AdvancedStrategy(
            name="idle", side="long", entry_setup="0", exit_rule="0",
            max_positions=1, qty_type="shares", quantity=1.0,
        )]
    result = run_module.run_backtest(
        strategies, data, 1000.0,
        {"bar_core": bar_core, "use_prev_bar_for_entries": False,
         "liquidate_on_end": False, "futures_margin": 50.0,
         "maintenance_margin_frac": 0.5, "maintenance_action_mode": mode,
         **(extra or {})},
    )
    assert len(states) == 1
    if bar_core == "auto":
        assert states[0].core_path == "core"
    return result, states[0]


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize(
    "mode,closes,extra,status,terminal",
    [
        ("warn_only", [100.0, 100.0, 5.0, 5.0], {}, "breach_warn_only", None),
        ("propose_conservative", [100.0, 100.0, 5.0, 5.0], {}, "actions_proposed", None),
        ("schedule_conservative", [100.0, 100.0, 5.0], {}, "actions_proposed", "end_of_data_pending"),
        ("schedule_conservative", [100.0, 100.0, 5.0, 5.0, 5.0, 5.0],
         {"maintenance_max_attempts": 2, "exit_volume_participation": 0.1},
         "actions_proposed", "max_attempts_exhausted"),
        ("schedule_conservative", [100.0, 100.0, 250.0, 250.0, 250.0],
         {}, "unrestorable", "unrestorable"),
    ],
)
def test_run_backtest_reports_maintenance_state(
    monkeypatch, bar_core, mode, closes, extra, status, terminal,
):
    result, state = _run(
        monkeypatch, bar_core=bar_core, closes=closes, mode=mode, extra=extra,
        side="short" if status == "unrestorable" else "long",
    )
    decisions = result["maintenance_decisions"]
    assert decisions == [asdict(decision) for decision in state.maintenance_decisions]
    assert any(decision["status"] == status for decision in decisions)
    assert result["maintenance_terminal_status"] == state.maintenance_terminal_status == terminal
    if status == "actions_proposed":
        action = next(decision for decision in decisions if decision["status"] == status)["proposed_actions"][0]
        assert isinstance(action, dict)
        assert action["strategy_index"] == action["symbol_index"] == 0
        assert action["reduction_only"] is True
    json.dumps(decisions, allow_nan=False)


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_multi_strategy_and_portfolio_report_the_same_account_decisions(monkeypatch, bar_core):
    results, state = _run(
        monkeypatch, bar_core=bar_core, closes=[100.0, 100.0, 5.0, 5.0],
        mode="propose_conservative", multi=True,
    )
    assert results[-1]["strategy_name"] == "PORTFOLIO"
    for result in results:
        assert result["maintenance_decisions"] == [asdict(decision) for decision in state.maintenance_decisions]
        assert result["maintenance_terminal_status"] is None


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_requested_maintenance_with_no_checks_reports_empty_decisions(monkeypatch, bar_core):
    result, state = _run(
        monkeypatch, bar_core=bar_core, closes=[100.0] * 3,
        mode="propose_conservative", extra={"futures_margin": 0.0},
    )
    assert state.maintenance_decisions == []
    assert result["maintenance_decisions"] == []
    assert result["maintenance_terminal_status"] is None


@pytest.mark.parametrize("bar_core", ["off", "auto"])
def test_disabled_maintenance_preserves_existing_result_payload(monkeypatch, bar_core):
    result, state = _run(
        monkeypatch, bar_core=bar_core, closes=[100.0] * 3,
        extra={"futures_margin": 0.0}, multi=True,
    )
    assert state.maintenance_decisions is None
    assert state.maintenance_terminal_status is None
    for row in result:
        assert "maintenance_decisions" not in row
        assert "maintenance_terminal_status" not in row


@pytest.mark.parametrize("bar_core", ["off", "auto"])
@pytest.mark.parametrize("margin,mode", [(0.0, "warn_only"), (1000.0, "propose_conservative"), (1000.0, "schedule_conservative")])
def test_results_aggregate_decisions_with_global_symbol_indexes(monkeypatch, bar_core, margin, mode):
    from examples.strategy_library.intraday.selector_first_premarket_gap_and_go import (
        ENGINE_OPTIONS, build_demo_data, create_strategy,
    )

    captures = []
    simulate = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = simulate(portfolio, **kwargs)
        captures.append((portfolio, state))
        return state

    monkeypatch.setattr(run_module, "run_simulation", capture)
    result = run_module.run_backtest(
        create_strategy(["ALPHA", "BETA"]),
        build_demo_data(sessions=25, symbols=["ALPHA", "BETA"]), 1000.0,
        {**ENGINE_OPTIONS, "bar_core": bar_core, "exit_time": "this_close",
         "futures_margin": margin,
         "maintenance_action_mode": mode},
    )
    assert len(captures) == 1
    if margin == 0.0:
        assert "maintenance_decisions" not in result
        assert "maintenance_terminal_status" not in result
        return
    expected = []
    terminal = None
    for portfolio, state in captures:
        for decision in state.maintenance_decisions:
            item = asdict(decision)
            for action in item["proposed_actions"]:
                symbol = portfolio.symbols[action["symbol_index"]]
                action["symbol_index"] = result["symbols"].index(symbol)
            expected.append(item)
        terminal = state.maintenance_terminal_status
    assert result["maintenance_decisions"] == expected
    assert result["maintenance_terminal_status"] == terminal
    if mode == "propose_conservative":
        actions = [action for item in expected for action in item["proposed_actions"]]
        assert actions
        assert {action["symbol_index"] for action in actions} == {1}
