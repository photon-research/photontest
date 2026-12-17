"""A run through the compiled core returns the same result as the loop.

Each seeded subset-A portfolio runs twice through ``run_backtest``: once on the
Python loop (``bar_core="off"``) and once with ``bar_core="auto"``, where the
core runs every bar. The whole result must be equal, and the second run must
really have used the core. Engine-corpus cases run in the core or fall back to
the loop with a reason, with the same result either way.
"""
from __future__ import annotations

import dataclasses
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import photontest.engine.run as run_module
from photontest import AdvancedStrategy
from photontest.engine.core.corpus import (
    _frame, alloc_order_case, allocation_case, beta_case, capital_case, category_case,
    coarse_case, dividend_case, entry_setup_case, event_realism_case, exit_rule_case,
    fill_latency_case, fill_round_case, group_caps_case, funding_case, guard_case,
    runtime_guard_case, hetero_session_case, interest_case, ledger_case, leverage_case,
    limit_extra_case, margin_case, mixed_clock_case, mode_case, next_close_case,
    partial_exit_case, prev_close_case, pyramid_case, quantity_case, roll_cost_case,
    selector_case, setup_skip_case, shared_cash_case, split_case, strategy_score_case,
    strategy_score_py_case, strategy_snapshot_case, subset_a_case, target_case, tracker_case,
    volume_cap_case,
)
from tests.core_corpus_inputs import cash_flow_inputs, corporate_action_inputs, roll_cost_inputs, is_a_loop_path
from photontest.engine.state_digest import state_digest
from tests.engine_corpus import CORPUS
from tests.depth import seeds

SEEDS = seeds(12, "CORE_RESULT_SEEDS")


def _run(build, bar_core: str):
    strategies, frame, options, capital = build()
    options = dict(options, bar_core=bar_core)
    paths: list[str | None] = []
    real = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        paths.append(state.core_path)
        return state

    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = run_module.run_backtest(strategies, frame, capital, options)
    finally:
        run_module.run_simulation = real
    return result, paths


@pytest.mark.parametrize("seed", SEEDS)
def test_core_result_equals_loop_result(seed: int) -> None:
    build = lambda: subset_a_case(seed)  # noqa: E731
    loop, loop_paths = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert loop_paths == [None]
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(6, "CORE_SESSION_SEEDS"))
def test_core_result_equals_loop_result_on_per_symbol_sessions(seed: int) -> None:
    build = lambda: hetero_session_case(seed)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(8, "CORE_MODE_SEEDS"))
def test_core_result_equals_loop_result_under_profile_modes(seed: int) -> None:
    build = lambda: mode_case(seed)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(8, "CORE_SELECTOR_SEEDS"))
def test_core_result_equals_loop_result_under_python_selectors(seed: int) -> None:
    build = lambda: selector_case(seed)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_TRACKER_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_trackers(family: str, seed: int) -> None:
    build = lambda: tracker_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_ALLOCATION_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_allocation_bases_and_weight_caps(family: str, seed: int) -> None:
    build = lambda: allocation_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_CAPITAL_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_core_result_equals_loop_result_with_capital_sizing(family: str, seed: int) -> None:
    build = lambda: capital_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_QUANTITY_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_core_result_equals_loop_result_with_runtime_quantities(family: str, seed: int) -> None:
    build = lambda: quantity_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_LEDGER_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital"])
def test_core_result_equals_loop_result_with_account_ledger(family: str, seed: int) -> None:
    """The ledger lives on the simulation state (not in the result file): the core's
    events reach it on a full run."""
    states = {}
    real = run_module.run_simulation

    def wrapper(portfolio, **kwargs):
        state = real(portfolio, **kwargs)
        states[kwargs["options"]["bar_core"]] = state
        return state

    strategies, frame, options, capital = ledger_case(seed, family)
    run_module.run_simulation = wrapper
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = {mode: run_module.run_backtest(strategies, frame, capital, dict(options, bar_core=mode))
                       for mode in ("off", "auto")}
    finally:
        run_module.run_simulation = real
    assert states["auto"].core_path == "core", states["auto"].core_path
    assert state_digest(results["auto"]) == state_digest(results["off"])
    assert states["auto"].account_ledger_events, "no ledger events"
    assert states["auto"].account_ledger_events == states["off"].account_ledger_events
    assert states["auto"].account_ledger_evidence_hash == states["off"].account_ledger_evidence_hash


@pytest.mark.parametrize("seed", seeds(3, "CORE_SHARED_CASH_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital", "quantity"])
def test_core_result_equals_loop_result_with_separate_strategy_cash(family: str, seed: int) -> None:
    build = lambda: shared_cash_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_ENTRY_SETUP_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_core_result_equals_loop_result_with_runtime_entry_setups(family: str, seed: int) -> None:
    build = lambda: entry_setup_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    # 8b A: a scope-account EntrySetup runs on the loop; the values are still the loop's
    assert core_paths == ["core"] or all(is_a_loop_path(path) for path in core_paths), core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_LIMIT_EXTRA_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_limit_extra(family: str, seed: int) -> None:
    build = lambda: limit_extra_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_EXIT_RULE_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_ast_exit_rules(family: str, seed: int) -> None:
    build = lambda: exit_rule_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_SETUP_SKIP_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_setup_skip_forms(family: str, seed: int) -> None:
    build = lambda: setup_skip_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_PARTIAL_EXIT_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "session"])
def test_core_result_equals_loop_result_with_partial_exits(family: str, seed: int) -> None:
    build = lambda: partial_exit_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_COARSE_SEEDS"))
@pytest.mark.parametrize("family", ["open", "close", "range", "mixed", "gaps", "windows"])
def test_core_result_equals_loop_result_with_coarse_bindings(family: str, seed: int) -> None:
    build = lambda: coarse_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_MARGIN_SEEDS"))
@pytest.mark.parametrize("family", ["mode", "selector", "tracker", "exit_cap", "spill"])
def test_core_result_equals_loop_result_with_futures_margin(family: str, seed: int) -> None:
    build = lambda: margin_case(seed, family)  # noqa: E731
    with cash_flow_inputs():
        loop, _ = _run(build, "off")
        core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_PREV_CLOSE_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "selector", "capital"])
def test_core_result_equals_loop_result_with_prev_close_equity_bases(family: str, seed: int) -> None:
    build = lambda: prev_close_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_NEXT_CLOSE_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "hetero", "coarse"])
def test_core_result_equals_loop_result_with_next_close_entries(family: str, seed: int) -> None:
    build = lambda: next_close_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_MIXED_CLOCK_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "tracker", "caps", "spill"])
def test_core_result_equals_loop_result_with_mixed_clocks(family: str, seed: int) -> None:
    build = lambda: mixed_clock_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_SCORE_SNAPSHOT_SEEDS"))
@pytest.mark.parametrize("case", ["score_selector", "score_rt", "snapshot_subset_a", "snapshot_selector"])
def test_core_result_equals_loop_result_with_scores_and_snapshots(case: str, seed: int) -> None:
    build = {"score_selector": lambda: strategy_score_py_case(seed, "selector"),
             "score_rt": lambda: strategy_score_py_case(seed, "rt_mode"),
             "snapshot_subset_a": lambda: strategy_snapshot_case(seed, "subset_a"),
             "snapshot_selector": lambda: strategy_snapshot_case(seed, "selector")}[case]
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_ALLOC_ORDER_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "caps"])
def test_core_result_equals_loop_result_with_alloc_order_layers(family: str, seed: int) -> None:
    build = lambda: alloc_order_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_RUNTIME_GUARD_SEEDS"))
def test_core_result_equals_loop_result_with_single_strategy_runtime_guards(seed: int) -> None:
    build = lambda: runtime_guard_case(seed, "single")  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_BETA_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "tracker", "capital"])
def test_core_result_equals_loop_result_with_beta_limits(family: str, seed: int) -> None:
    build = lambda: beta_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_CATEGORY_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_core_result_equals_loop_result_with_category_caps(family: str, seed: int) -> None:
    build = lambda: category_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_GUARD_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode"])
def test_core_result_equals_loop_result_with_stripped_setup_skip_guards(family: str, seed: int) -> None:
    build = lambda: guard_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_FILL_ROUND_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_fill_price_rounding(family: str, seed: int) -> None:
    build = lambda: fill_round_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_LEVERAGE_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "selector", "capital"])
def test_core_result_equals_loop_result_with_leverage(family: str, seed: int) -> None:
    build = lambda: leverage_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_LATENCY_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_fill_latency(family: str, seed: int) -> None:
    build = lambda: fill_latency_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_VOLUME_CAP_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_volume_participation_cap(family: str, seed: int) -> None:
    build = lambda: volume_cap_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_PYRAMID_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "capital", "cash_capital"])
def test_core_result_equals_loop_result_with_pyramiding(family: str, seed: int) -> None:
    build = lambda: pyramid_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_GROUP_CAPS_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode"])
def test_core_result_equals_loop_result_with_stats_group_caps(family: str, seed: int) -> None:
    build = lambda: group_caps_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_CARRY_SEEDS"))
@pytest.mark.parametrize("case", [funding_case, interest_case], ids=["funding", "interest"])
@pytest.mark.parametrize("family", ["subset_a", "cash", "ledger"])
def test_core_result_equals_loop_result_with_funding_and_interest(case, family: str, seed: int) -> None:
    build = lambda: case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_ACTION_SEEDS"))
@pytest.mark.parametrize("case", [dividend_case, split_case], ids=["dividend", "split"])
@pytest.mark.parametrize("family", ["subset_a", "tracker", "ledger"])
def test_core_result_equals_loop_result_with_corporate_actions(case, family: str, seed: int) -> None:
    build = lambda: case(seed, family)  # noqa: E731
    with corporate_action_inputs():
        loop, _ = _run(build, "off")
        core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(3, "CORE_ROLL_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "tracker", "cash", "ledger"])
def test_core_result_equals_loop_result_with_roll_cost(family: str, seed: int) -> None:
    build = lambda: roll_cost_case(seed, family)  # noqa: E731
    with roll_cost_inputs():
        loop, _ = _run(build, "off")
        core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_TARGET_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "dividend",
                                    "split", "interest", "roll"])
def test_core_result_equals_loop_result_with_target_mode(family: str, seed: int) -> None:
    """Target strategies run in the core, the target payload and TargetState included; a
    run the loop stops (a tracker's non-positive planning equity) stops the core too."""
    build = lambda: target_case(seed, family)  # noqa: E731
    with corporate_action_inputs(), roll_cost_inputs():
        try:
            loop, _ = _run(build, "off")
        except ValueError as exc:
            with pytest.raises(ValueError, match=re.escape(str(exc))):
                _run(build, "auto")
            return
        core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_TARGET_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "tracker"])
def test_core_result_equals_loop_result_with_runtime_targets(family: str, seed: int) -> None:
    build = lambda: target_case(seed, family, runtime=True)  # noqa: E731
    try:
        loop, _ = _run(build, "off")
    except ValueError as exc:
        with pytest.raises(ValueError, match=re.escape(str(exc))):
            _run(build, "auto")
        return
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("seed", seeds(4, "CORE_EVENT_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_core_result_equals_loop_result_with_event_realism(family: str, seed: int) -> None:
    """A run the loop completes finishes in the core; a run the loop stops with an
    event-realism input error stops the core, and the loop rerun raises that error."""
    build = lambda: event_realism_case(seed, family)  # noqa: E731
    try:
        loop, _ = _run(build, "off")
    except ValueError as exc:
        with pytest.raises(ValueError, match=re.escape(str(exc))):
            _run(build, "auto")
        return
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_engine_corpus_results_equal_on_either_path(case) -> None:
    """Each engine-corpus case runs in the core or falls back with a reason;
    either way the result equals the loop's."""
    build = lambda: (*case.build(), case.initial_capital)  # noqa: E731
    loop, _ = _run(build, "off")
    auto, paths = _run(build, "auto")
    assert len(paths) == 1 and (paths[0] == "core" or paths[0].startswith("unsupported:")), paths
    assert state_digest(auto) == state_digest(loop)


def _raising_case(seed: int, change):
    def build():
        strategies, frame, options, capital = subset_a_case(seed)
        return (*change(strategies, options), frame, capital)

    def run(bar_core: str) -> str:
        strategies, options, frame, capital = build()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises((ValueError, OverflowError)) as info:
                run_module.run_backtest(strategies, frame, capital, dict(options, bar_core=bar_core))
        return f"{type(info.value).__name__}: {info.value}"

    return run


def test_invalid_max_entries_raises_the_same_error_on_either_path() -> None:
    """A MaxEntries allowance that is not a whole number stops the core; the loop then
    reruns and raises its own error."""
    def change(strategies, options):
        groups = [{"name": "me", "strategies": [strategies[0].name], "max_entries": "1.5"}]
        return strategies, dict(options, stats_groups=groups)

    run = _raising_case(0, change)
    assert run("auto") == run("off")


def test_max_setups_overflow_raises_the_same_error_on_either_path() -> None:
    def change(strategies, options):
        return [dataclasses.replace(strategies[0], max_setups="1e10 + 0 * S.Positions"),
                *strategies[1:]], options

    run = _raising_case(0, change)
    assert run("auto") == run("off")


def _tiny_portfolio(entry_row: int = 1):
    from photontest.engine.compiler import compile_portfolio

    d, n = 6, 2
    close = np.tile(np.asarray([50.0, 150.0]), (d, 1))
    entry = np.zeros((d, n), dtype=bool)
    entry[entry_row, :] = True
    mats = {"O": close.copy(), "H": close + 0.01, "L": close - 0.01, "C": close,
            "V": np.full((d, n), 1e9), "is_in_universe": np.ones((d, n), dtype=bool),
            "entry": entry, "score": np.tile(np.asarray([2.0, 1.0]), (d, 1))}

    class _S:
        name = "s"; side = "long"; max_positions = 2; qty_type = "shares"; quantity = 100.0
        entry_setup = "entry"; setup_score = "score"; entry_limit = None; entry_stop = None
        exit_rule = "0"; allow_pyramid = False; max_pyramid = 0

    portfolio = compile_portfolio([_S()], mats, options={"use_prev_bar_for_entries": False},
                                  initial_capital=100_000.0)
    portfolio.symbols = ["EARLY", "TARGET"]
    portfolio.bar_dates = [f"2024-01-0{day}" for day in range(1, d + 1)]
    return portfolio






def test_entry_score_orders_resting_order_creation() -> None:
    """With an EntryScore, resting orders are created in descending score order, which an
    EntrySkip on the pending count observes."""
    def build():
        rng = np.random.default_rng(7)
        frame = _frame(rng, pd.bdate_range("2022-01-03", periods=200), 6, gaps=False, nan_fields=False)
        strategy = AdvancedStrategy(
            name="s0", side="long", entry_setup="C > 0", setup_score="C",
            exit_rule="BarsHeld >= 2", max_positions=6, max_per_turn=6, qty_type="shares",
            quantity=10.0, entry_limit="C * 0.985", entry_score="-C",
            entry_skip="PendingCount >= 1", entry_time="intraday",
        )
        options = {"allocator_mode": "realtest", "selector_mode": "realtest",
                   "rt_selection_mode": "default", "working_orders_mode": "creation_time",
                   "liquidate_on_end": True, "qty_round_step": 0, "entry_order_days": 3}
        return [strategy], frame, options, 100_000.0

    loop, _ = _run(build, "off")
    core, paths = _run(build, "auto")
    assert paths == ["core"], paths
    assert state_digest(core) == state_digest(loop)


def test_audit_without_full_init_warns_once_on_either_path() -> None:
    """When the strategy allocations do not cover the account, the audit's side 2
    degrades and the loop warns once; the core emits the same warning in place."""
    from photontest.engine.driver import run_simulation

    options = {"working_orders_mode": "creation_time", "liquidate_on_end": True,
               "accounting_audit": True}
    outcome = {}
    for mode in ("off", "auto"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            portfolio = _tiny_portfolio()
            portfolio.strategies[0].allocation = 0.5
            state = run_simulation(portfolio, selector_mode="realtest",
                                   options=dict(options, bar_core=mode))
        side2 = [w for w in caught if "accounting_audit side2 degraded" in str(w.message)]
        outcome[mode] = (state.core_path, len(side2), state_digest(state.trades),
                         state_digest(state.equity_curves))
    assert outcome["auto"][0] == "core"
    assert outcome["auto"][1:] == outcome["off"][1:]
    assert outcome["off"][1] == 1


@pytest.mark.parametrize("seed", seeds(3, "CORE_SCORE_SEEDS"))
@pytest.mark.parametrize("family", ["subset_a", "tracker"])
def test_core_result_equals_loop_result_with_strategy_scores(family: str, seed: int) -> None:
    build = lambda: strategy_score_case(seed, family)  # noqa: E731
    loop, _ = _run(build, "off")
    core, core_paths = _run(build, "auto")
    assert core_paths == ["core"], core_paths
    assert state_digest(core) == state_digest(loop)


@pytest.mark.parametrize(("selector_mode", "working_orders_mode"),
                         [("sequential", None), ("realtest", "creation_time")])
def test_idle_tracker_leaves_real_reentry_unchanged_in_the_core(
        selector_mode: str, working_orders_mode: str | None) -> None:
    """The real strategy holds S0 and S1 scores higher; S0's stop frees the only slot
    on bar 1. Re-entry allocation schedules S1, which cannot re-enter this bar, so the
    strategy ends flat, with or without an idle tracker, on either path."""
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    px = np.full((2, 2), 100.0)
    mats = {"O": px.copy(), "H": px.copy(), "L": px.copy(), "C": px.copy(),
            "is_in_universe": np.ones((2, 2), dtype=bool),
            "entry": np.asarray([[True, False], [True, True]]),
            "score": np.asarray([[1.0, 2.0], [1.0, 2.0]])}
    mats["L"][1, 0] = 80.0
    real = AdvancedStrategy(name="Real", side="long", entry_setup="entry", setup_score="score",
                            exit_rule="False", exit_stop="90", max_positions=1,
                            qty_type="shares", quantity=1.0)
    tracker = AdvancedStrategy(name="Shadow", side="long", entry_setup="False", setup_score="1",
                               exit_rule="False", max_positions=3, qty_type="shares",
                               quantity=1.0, is_tracker=True)
    options = {"fee_bps": 0.0, "slippage_bps": 0.0, "block_same_bar_reentry": False}
    if working_orders_mode is not None:
        options["working_orders_mode"] = working_orders_mode

    def run(strategies, bar_core):
        portfolio = compile_portfolio(strategies, mats, options={"use_prev_bar_for_entries": False},
                                      initial_capital=100_000.0, symbols=["S0", "S1"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return run_simulation(portfolio, selector_mode=selector_mode,
                                  options=dict(options, bar_core=bar_core))

    alone = run([real], "auto")
    core = run([real, tracker], "auto")
    loop = run([real, tracker], "off")
    assert (alone.core_path, core.core_path) == ("core", "core")
    assert state_digest(core.trades) == state_digest(loop.trades)
    assert state_digest(core.equity_curves) == state_digest(loop.equity_curves)
    assert core.trades[0] == alone.trades[0]
    np.testing.assert_array_equal(core.active[0], alone.active[0])
    assert not core.active[0].any()
