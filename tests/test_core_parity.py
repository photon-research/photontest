"""Spike Gate A: the subset-A kernel equals the Python loop bit for bit (plan 12).

Each seeded portfolio runs once through the loop with a per-bar projection of
every carried value; the kernel replays the same bars and must match every
projection, the trades, the equity curves and the runtime warnings. Every
fifth seed also runs the rewind test: snapshot the kernel at K, continue to
M, restore, finish, and compare with an uninterrupted run.
"""
from __future__ import annotations

import dataclasses
import warnings

import pytest

from photontest.engine.core.corpus import (
    alloc_order_case, allocation_case, beta_case, capital_case, cash_flow_case, category_case,
    coarse_case, dividend_case, entry_setup_case, event_realism_case, excursion_case,
    exit_cap_case, exit_rule_case, exit_slots_case, fill_latency_case, fill_round_case,
    group_caps_case, funding_case, guard_case, runtime_guard_case, hetero_session_case,
    interest_case, ledger_case, leverage_case, limit_extra_case, margin_case, mixed_clock_case,
    mode_case, next_close_case, partial_exit_case, prev_close_case, pyramid_case,
    quantity_case, rebalance_case, reduce_case, roll_cost_case, rt_round_case, same_bar_case,
    selector_case, setup_skip_case, shared_cash_case, spill_case, split_case,
    strategy_score_case, strategy_score_py_case, strategy_snapshot_case, subset_a_case,
    target_case, tracker_case, volume_cap_case, working_priority_case, benchmark_case,
    coverage_case,
)
from tests.core_corpus_inputs import cash_flow_inputs, corporate_action_inputs, roll_cost_inputs, a_loop_path
from photontest.engine.core.harness import run_parity
from tests.depth import seeds

SEEDS = seeds(60, "SPIKE_SEEDS")
SESSION_SEEDS = seeds(20, "SESSION_SEEDS")
MODE_SEEDS = seeds(40, "MODE_SEEDS")
SELECTOR_SEEDS = seeds(40, "SELECTOR_SEEDS")
TRACKER_SEEDS = seeds(20, "TRACKER_SEEDS")
EVENT_SEEDS = seeds(12, "EVENT_SEEDS")
ALLOCATION_SEEDS = seeds(12, "ALLOCATION_SEEDS")
CAPITAL_SEEDS = seeds(12, "CAPITAL_SEEDS")
QUANTITY_SEEDS = seeds(12, "QUANTITY_SEEDS")
LEDGER_SEEDS = seeds(8, "LEDGER_SEEDS")
SHARED_CASH_SEEDS = seeds(10, "SHARED_CASH_SEEDS")
ENTRY_SETUP_SEEDS = seeds(12, "ENTRY_SETUP_SEEDS")
LIMIT_EXTRA_SEEDS = seeds(12, "LIMIT_EXTRA_SEEDS")
EXIT_RULE_SEEDS = seeds(12, "EXIT_RULE_SEEDS")
SETUP_SKIP_SEEDS = seeds(12, "SETUP_SKIP_SEEDS")
PARTIAL_EXIT_SEEDS = seeds(10, "PARTIAL_EXIT_SEEDS")
CATEGORY_SEEDS = seeds(12, "CATEGORY_SEEDS")
GUARD_SEEDS = seeds(12, "GUARD_SEEDS")
FILL_ROUND_SEEDS = seeds(10, "FILL_ROUND_SEEDS")
LEVERAGE_SEEDS = seeds(12, "LEVERAGE_SEEDS")
LATENCY_SEEDS = seeds(12, "LATENCY_SEEDS")
VOLUME_CAP_SEEDS = seeds(10, "VOLUME_CAP_SEEDS")
PYRAMID_SEEDS = seeds(8, "PYRAMID_SEEDS")
ROLL_SEEDS = seeds(10, "ROLL_SEEDS")
GROUP_CAPS_SEEDS = seeds(10, "GROUP_CAPS_SEEDS")
CARRY_SEEDS = seeds(10, "CARRY_SEEDS")
ACTION_SEEDS = seeds(8, "ACTION_SEEDS")
SCORE_SEEDS = seeds(10, "SCORE_SEEDS")
TARGET_SEEDS = seeds(10, "TARGET_SEEDS")
COVERAGE_SEEDS = seeds(11)


@pytest.mark.parametrize("seed", SEEDS)
def test_kernel_matches_loop(seed: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: subset_a_case(seed), rewind_splits=6 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SESSION_SEEDS)
def test_kernel_matches_loop_on_per_symbol_sessions(seed: int) -> None:
    """Per-symbol session windows: decision, execution, owner, next-open and expiry
    maps are read at (bar, symbol)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: hetero_session_case(seed), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", MODE_SEEDS)
def test_kernel_matches_loop_under_profile_modes(seed: int) -> None:
    """Default selection, unclocked longer-lived working orders, entry time None, sparse
    account caps."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: mode_case(seed), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SELECTOR_SEEDS)
def test_kernel_matches_loop_under_python_selectors(seed: int) -> None:
    """The sequential, turns and global selectors (the managed default path)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: selector_case(seed), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", TRACKER_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_trackers(family: str, seed: int) -> None:
    """Tracker strategies: outside the account's cash, exposure and caps."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: tracker_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", EVENT_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_event_realism(family: str, seed: int) -> None:
    """Event realism: blocked fills, event costs, the re-priced entry and the loop's
    input errors (zero volume, missing rows), which stop the kernel in the same bar."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: event_realism_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", ALLOCATION_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_allocation_bases_and_weight_caps(family: str, seed: int) -> None:
    """Cash and strategy-equity sizing bases, and exposure caps as weights of eq_mtm."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: allocation_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", CAPITAL_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_capital_sizing(family: str, seed: int) -> None:
    """A capital factor or fixed capital: effective bases, the entry budget, frozen-fill
    clips, effective exposure ratios, and the block on new exposure after a crash."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: capital_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", QUANTITY_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_runtime_quantities(family: str, seed: int) -> None:
    """Quantity formulas (FlatExpr and AST family) with the allocator's live counts, each
    fill pass's snapshot counts and the counts queued with deferred ThisClose batches."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: quantity_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", COVERAGE_SEEDS)
def test_kernel_matches_loop_with_entry_coverage_draw(seed: int) -> None:
    strategies, _, _, _ = coverage_case(seed)
    assert all(strategy.qty_price == "fill_price" for strategy in strategies)
    assert {strategy.qty_type for strategy in strategies} >= {"money", "percent", "shares"}
    assert strategies[0].entry_stop and strategies[0].entry_limit
    assert strategies[1].entry_stop == "0" and strategies[1].entry_limit
    assert strategies[2].entry_stop and strategies[2].entry_limit == "0"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: coverage_case(seed), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


def test_entry_coverage_draw_rejects_candidates() -> None:
    import photontest.engine.run as run_module

    strategies, frame, options, capital = coverage_case(0)
    options = {**options, "trace_strategies": [strategies[0].name], "bar_core": "off"}
    states = []
    original = run_module.run_simulation

    def capture(portfolio, **kwargs):
        state = original(portfolio, **kwargs)
        states.append(state)
        return state

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(run_module, "run_simulation", capture)
        run_module.run_backtest(strategies, frame, capital, options)
    records = [record for record in states[0].allocator_trace if record.get("event_type") == "allocation"]
    assert any(record["candidate_count"] > record["scheduled_count"] for record in records)


@pytest.mark.parametrize("seed", COVERAGE_SEEDS)
def test_kernel_matches_loop_with_benchmark_and_combined_overlap(seed: int) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: benchmark_case(seed, "cap"), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", LEDGER_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital"])
def test_kernel_matches_loop_with_account_ledger(family: str, seed: int) -> None:
    """The account ledger audit: the same events, sequence numbers and evidence hash."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: ledger_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SHARED_CASH_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital", "quantity"])
def test_kernel_matches_loop_with_separate_strategy_cash(family: str, seed: int) -> None:
    """shared_cash=False: per-strategy cash buckets for Cash, the sizing clip, MinFreeCash,
    the capital budget and strategy equity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: shared_cash_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", ENTRY_SETUP_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_runtime_entry_setups(family: str, seed: int) -> None:
    """Runtime entry setups: flat Extern position gates, combined and named-scope
    PositionSum, static gates in front of runtime clauses."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: entry_setup_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    # 8b A: a scope-account EntrySetup runs on the loop (its values asserted there)
    assert report.ok or a_loop_path(report.mismatch, lambda: entry_setup_case(seed, family)), report.mismatch


@pytest.mark.parametrize("seed", LIMIT_EXTRA_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_limit_extra(family: str, seed: int) -> None:
    """Limit extra: intraday limit entries need the bar to trade through the limit by it."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: limit_extra_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", EXIT_RULE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_ast_exit_rules(family: str, seed: int) -> None:
    """Exit rules of the AST family (offsets by BarsHeld), no warning, finite non-zero."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: exit_rule_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", seeds(3))
def test_setup_skip_ordernetexp_matches_the_loop(seed: int) -> None:
    """An AST-family SetupSkip reads OrderNetExp like the FlatExpr one (SSG-5: the loop
    used to pass 0.0 there, and the kernel mirrored it)."""
    def build():
        strategies, frame, options, capital = subset_a_case(seed)
        out = [dataclasses.replace(st, setup_skip=(
            f"(Combined(PositionSum({'side < 0' if st.side == 'long' else 'side > 0'}, symbol)) > 0)"
            " | (abs(OrderNetExp) > 0.000001)")) for st in strategies]
        return out, frame, options, capital

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(build, rewind_splits=0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SETUP_SKIP_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector"])
def test_kernel_matches_loop_with_setup_skip_forms(family: str, seed: int) -> None:
    """Scoped Extern SetupSkips, AST OrderNetExp, and the full-RealTest-compatibility and
    library switches (without stripped guards)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: setup_skip_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", [6, 31])  # clocked and unclocked ThisClose
def test_kernel_matches_loop_with_this_close_qty_final(seed: int) -> None:
    """Deferred ThisClose fills: QtyFinal reads the cash captured before the bar's first
    fill."""
    def build():
        strategies, frame, options, capital = mode_case(seed)
        assert any(st.entry_time == "this_close" for st in strategies)
        strategies = [dataclasses.replace(st, qty_final="Cash * 0.02 / C")
                      if st.entry_time == "this_close" else st for st in strategies]
        return strategies, frame, options, capital

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(build)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", PARTIAL_EXIT_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "session", "ledger", "cash",
                                    "capital"])
def test_kernel_matches_loop_with_partial_exits(family: str, seed: int) -> None:
    """ExitQty / ExitStopQty / ExitLimitQty fractions at every exit site."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: partial_exit_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", CATEGORY_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_category_caps(family: str, seed: int) -> None:
    """Strategy and StatsGroup MaxSameCategory, the legacy MaxSameCat and exposure groups."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: category_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", GUARD_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "clock", "hetero"])
def test_kernel_matches_loop_with_stripped_setup_skip_guards(family: str, seed: int) -> None:
    """NetExp > maxlongnetexposure guards the RealTest allocator enforces under its three
    switches (elsewhere the clause stays in the runtime SetupSkip), with invalid cap cells;
    clocked strategies read the caps at each symbol's source row, and the clocked families
    also draw an ordinary varying helper, which must leave authored caps unchanged."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: guard_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", FILL_ROUND_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "event"])
def test_kernel_matches_loop_with_fill_price_rounding(family: str, seed: int) -> None:
    """fill_price_round_step: the nearest tick after costs, ties to even, except for
    strategies with their own PriceRound."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: fill_round_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", LEVERAGE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "capital", "tracker"])
def test_kernel_matches_loop_with_leverage(family: str, seed: int) -> None:
    """Buying-power sizing: the sizing clip, the frozen re-clip and the QtyFinal clamp,
    the RealTest allocator's running long value, and the one-shot warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: leverage_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", LATENCY_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "event"])
def test_kernel_matches_loop_with_fill_latency(family: str, seed: int) -> None:
    """The latent market queue (filled at the end of bar t+N at its open) and dormant
    stop/limit working orders with their expiry extended by N."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: fill_latency_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", VOLUME_CAP_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital"])
def test_kernel_matches_loop_with_volume_participation_cap(family: str, seed: int) -> None:
    """max_volume_participation (truncate): entry fills cut to a share of the bar's volume."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: volume_cap_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", PYRAMID_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital", "partial", "cash",
                                    "cash_capital", "ledger", "setup", "event", "leverage", "volume"])
def test_kernel_matches_loop_with_pyramiding(family: str, seed: int) -> None:
    """Pyramid adds at the close under the account, dollar, exposure-group and StatsGroup
    caps and the cash floor, the blended basis, and the pyramid trailing stop."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: pyramid_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    # 8b A: a scope-account EntrySetup runs on the loop (its values asserted there)
    assert report.ok or a_loop_path(report.mismatch, lambda: pyramid_case(seed, family)), report.mismatch


@pytest.mark.parametrize("seed", ROLL_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "partial"])
def test_kernel_matches_loop_with_roll_cost(family: str, seed: int) -> None:
    """Futures roll cost at bar start: the scale, the absolute basis, trackers' carry,
    separate accounts, per-trade attribution through partial exits and the ledger."""
    with warnings.catch_warnings(), roll_cost_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: roll_cost_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", GROUP_CAPS_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker"])
def test_kernel_matches_loop_with_stats_group_caps(family: str, seed: int) -> None:
    """StatsGroup count and value caps, with the working orders in the book."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: group_caps_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", CARRY_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "partial"])
def test_kernel_matches_loop_with_funding(family: str, seed: int) -> None:
    """Perpetual funding at the close: trackers' carry, separate accounts, attribution, ledger."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: funding_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", CARRY_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "capital",
                                    "partial"])
def test_kernel_matches_loop_with_interest(family: str, seed: int) -> None:
    """Financing interest per position and balances_v1 account interest (the compensated
    cash sum), with the component totals and the ledger."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: interest_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", ACTION_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "partial",
                                    "event"])
def test_kernel_matches_loop_with_dividends(family: str, seed: int) -> None:
    """Separate cash dividends at bar start: trackers' carry, separate accounts, the ledger."""
    with warnings.catch_warnings(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: dividend_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", ACTION_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "ledger", "partial", "pyramid",
                                    "latency", "hetero"])
def test_kernel_matches_loop_with_splits(family: str, seed: int) -> None:
    """Stock splits at bar start: positions, resting orders, watermarks, pyramid best
    fills, latent orders (not rescaled) and the carried mark on a missing bar."""
    with warnings.catch_warnings(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: split_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", [1, 2])
def test_non_finite_exit_fraction_warns_at_every_refresh_and_fill(seed: int) -> None:
    """A non-finite fraction on intraday stop and limit exits: the loop evaluates it at
    each refresh and again at the fill, warning every time, and exits in full."""
    def build():
        strategies, frame, options, capital = subset_a_case(seed)
        out = []
        for st in strategies:
            short = st.side == "short"
            out.append(dataclasses.replace(
                st, exit_stop="FillPrice * 1.03" if short else "FillPrice * 0.97",
                exit_limit="FillPrice * 0.95" if short else "FillPrice * 1.05",
                exit_qty="pow(BarsHeld - BarsHeld - 1, 0.5)"))  # NaN (x/0 is 0, divide_values)
        return out, frame, options, capital

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(build, rewind_splits=0)
    assert report.ok, report.mismatch
    assert report.warnings > 0


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "capital"])
def test_kernel_matches_loop_with_strategy_scores(family: str, seed: int) -> None:
    """Static StrategyScores: the RealTest allocator's strategy turns, highest score first."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: strategy_score_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_realtest_same_bar_path(family: str, seed: int) -> None:
    """rt_same_bar_entry_exit_policy="realtest_bar_path": same-bar exits filtered per kind."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: same_bar_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker"])
def test_kernel_matches_loop_with_realtest_price_round_matrix(family: str, seed: int) -> None:
    """rt_price_round_field ticks with the missing-field fallbacks (not explicit ticks)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: rt_round_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital"])
def test_kernel_matches_loop_with_rebalance(family: str, seed: int) -> None:
    """Calendar and threshold rebalance trims at the close."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: rebalance_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "partial", "event", "pyramid",
                                    "split", "spill"])
def test_kernel_matches_loop_with_exit_volume_cap(family: str, seed: int) -> None:
    """exit_volume_participation: capped exits and the drain of their rests at the close."""
    with warnings.catch_warnings(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: exit_cap_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "partial", "cash", "event",
                                    "latency", "pyramid", "split"])
def test_kernel_matches_loop_with_volume_spill(family: str, seed: int) -> None:
    """volume_overflow="spill": the bar's remaining budget, remainders carried as working
    orders that add to their position, the cancel policy, expiry exemption and clears."""
    with warnings.catch_warnings(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: spill_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "cash_tracker", "ledger",
                                    "capital", "partial"])
def test_kernel_matches_loop_with_cash_flows(family: str, seed: int) -> None:
    """CashInOut / FeesInOut at bar start, split over separate accounts, with the ledger."""
    with warnings.catch_warnings(), cash_flow_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: cash_flow_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["open", "close", "range", "mixed", "gaps", "windows"])
def test_kernel_matches_loop_with_coarse_bindings(family: str, seed: int) -> None:
    """Coarse execution bindings: Daily-only symbols on a finer panel, their phase prices,
    carried marks, eligibility rows and published closes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: coarse_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "ledger", "capital",
                                    "partial", "pyramid", "latency", "spill", "exit_cap"])
def test_kernel_matches_loop_with_futures_margin(family: str, seed: int) -> None:
    """Futures maintenance margin: the close check, its decisions and warning, next-open
    liquidations with their attempt bound, and the exposure gate while any is queued."""
    with warnings.catch_warnings(), cash_flow_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: margin_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital"])
def test_kernel_matches_loop_with_prev_close_equity_bases(family: str, seed: int) -> None:
    """alloc_uses_prev_close_equity / setupskip_uses_prev_close_equity: the allocation bases,
    or SetupSkip's Equity and exposure denominator, from the previous close equity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: prev_close_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "partial", "pyramid", "spill",
                                    "coarse"])
def test_kernel_matches_loop_with_trade_excursions(family: str, seed: int) -> None:
    """track_excursions: per-trade MAE/MFE from the bar's range, carried through partial
    exits and adds, reset by a new position, written into every trade record."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: excursion_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "capital", "quantity",
                                    "latency", "spill", "pyramid", "category", "event", "hetero", "partial",
                                    "setup_skip", "coarse"])
def test_kernel_matches_loop_with_next_close_entries(family: str, seed: int) -> None:
    """NextClose entries: filled at the entry bar's close (market, or a stop/limit judged at
    the close), sized at the open context; scheduled ones size from the decision row's
    recorded equity and cash."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: next_close_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "capital", "quantity",
                                    "spill", "pyramid", "category", "event", "partial", "setup_skip", "caps",
                                    "dividend", "exit_cap"])
def test_kernel_matches_loop_with_mixed_clocks(family: str, seed: int) -> None:
    """Clocked trackers beside unclocked strategies: scheduled price orders with
    owner-period expiry beside ordinary working orders."""
    with warnings.catch_warnings(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: mixed_clock_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["selector", "tracker", "cash", "capital", "category", "setup_skip",
                                    "entry_setup", "latency", "quantity", "rt_mode", "rt_tracker", "hetero"])
def test_kernel_matches_loop_with_dynamic_strategy_scores(family: str, seed: int) -> None:
    """StrategyScores under the Python selectors and score formulas under every selector,
    evaluated once per bar before the allocation; a non-finite value keeps the last one."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: strategy_score_py_case(seed, family),
                            rewind_splits=4 if seed % 5 == 0 else 0)
    # 8b A: a scope-account EntrySetup or SetupScore runs on the loop (its values asserted there)
    assert report.ok or a_loop_path(report.mismatch, lambda: strategy_score_py_case(seed, family)), report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "capital", "pyramid",
                                    "latency", "partial", "spill", "exit_cap", "hetero", "margin", "funding",
                                    "split", "dividend", "point_value"])
def test_kernel_matches_loop_with_strategy_snapshots(family: str, seed: int) -> None:
    """StrategyM2M, StrategyMAE/MFE, StrategyEquity and the drawdown variables in exit rules
    and runtime exit levels, at every exit phase."""
    with warnings.catch_warnings(), cash_flow_inputs(), corporate_action_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: strategy_snapshot_case(seed, family),
                            rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "allocation", "capital", "caps", "groups",
                                    "pyramid", "category", "leverage"])
def test_kernel_matches_loop_with_reduce(family: str, seed: int) -> None:
    """RealTest Reduce: a candidate blocked by a continuous cap is shrunk to the smallest
    headroom, floored to the Reduce step and QtyMin, then re-checked on the StatsGroup book."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: reduce_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital", "cash", "partial",
                                    "hetero", "pyramid", "category", "spill", "latency"])
def test_kernel_matches_loop_with_exit_slots(family: str, seed: int) -> None:
    """exit_before_alloc (intraday exits before the allocation, at the previous close
    equity), the exited-slot modes and freed-slot staging."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: exit_slots_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "cash", "latency", "spill",
                                    "hetero", "capital", "entry_setup"])
def test_kernel_matches_loop_with_working_order_priority(family: str, seed: int) -> None:
    """working_order_priority "creation" and "score": the resting-order and fill order."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: working_priority_case(seed, family),
                            rewind_splits=4 if seed % 5 == 0 else 0)
    # 8b A: a scope-account EntrySetup or SetupScore runs on the loop (its values asserted there)
    assert report.ok or a_loop_path(report.mismatch, lambda: working_priority_case(seed, family)), report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["single", "subset_a", "mode", "selector", "setup_skip", "cash"])
def test_kernel_matches_loop_with_runtime_setupskip_guards(family: str, seed: int) -> None:
    """Runtime SetupSkip guards preserve the running book and Combined scope."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: runtime_guard_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "capital", "caps", "hetero"])
def test_kernel_matches_loop_with_alloc_order_layers(family: str, seed: int) -> None:
    """Reduce, exit slots and working order priority drawn together."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: alloc_order_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", SCORE_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "allocation", "capital", "cash", "next_close",
                                    "pyramid", "spill", "latency", "category", "coarse"])
def test_kernel_matches_loop_with_beta_limits(family: str, seed: int) -> None:
    """Benchmark-beta exposure limits: the allocator's beta capacity and missing-beta blocks,
    the per-bar beta book and its counts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: beta_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch

@pytest.mark.parametrize("seed", TARGET_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "selector", "tracker", "capital", "cash", "ledger",
                                    "dividend", "split", "funding", "interest", "roll"])
def test_kernel_matches_loop_with_target_mode(family: str, seed: int) -> None:
    """Target strategies beside ordinary ones: the planner (candidate order, eligibility,
    MaxPerTurn, lots, symbol and account caps, owned-exposure reduction, deadband, error
    decisions), working orders, the account's external nets (caps, volume budget, one price
    and commission) and tracker batches, attribution fills over FIFO lots, liquidations, and
    the target slots' own sides in every account sum, carry flow and corporate action."""
    with warnings.catch_warnings(), corporate_action_inputs(), roll_cost_inputs():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: target_case(seed, family), rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize("seed", TARGET_SEEDS)
@pytest.mark.parametrize("family", ["subset_a", "mode", "tracker", "cash", "capital"])
def test_kernel_matches_loop_with_runtime_targets(family: str, seed: int) -> None:
    """FlatExpr targets reading the target slot's shares, side and bars held, with the
    formula's own exposure context (marks at the open for NextOpen and NextClose)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: target_case(seed, family, runtime=True),
                            rewind_splits=4 if seed % 5 == 0 else 0)
    assert report.ok, report.mismatch


@pytest.mark.parametrize(("family", "seed", "runtime"), [("capital", 4, True), ("subset_a", 5, False)])
def test_kernel_intrabar_level_markers_start_unset(family: str, seed: int, runtime: bool) -> None:
    """Regression (beyond the quick seed grid): the kernel's per-bar Wave S markers start unset on
    every run_bars call. capital-4 runtime: a fresh scratch's zero bar row read as resting levels
    set on bar 0, so a short-declared target slot filled long at ThisClose was stopped out at once.
    subset_a-5: a rewind to bar K skipped K's opening levels, the abandoned run having marked K."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = run_parity(lambda: target_case(seed, family, runtime=runtime), rewind_splits=4)
    assert report.ok, report.mismatch
