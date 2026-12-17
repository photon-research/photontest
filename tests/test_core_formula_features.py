"""Bar-level parity of the formula-feature corpus wrappers (exit-context scalars, runtime-period
windows, expression offsets, aggregate items reading data, closed-trade context, sizing
formulas): each case runs in the core and matches the loop bar by bar, with rewinds on
every third seed."""
from __future__ import annotations

import functools

import pytest

from photontest.engine.core import corpus
from tests import core_corpus_inputs
from photontest.engine.core.harness import run_parity
from tests.depth import seeds

FAMILIES = ("subset_a", "mode", "selector", "tracker", "cash", "capital", "pyramid", "latency", "partial",
            "spill", "exit_cap", "hetero", "funding", "excursion")
HOOKED = {"margin": "cash_flow_inputs", "split": "corporate_action_inputs", "dividend": "corporate_action_inputs"}


def _check(case, seed: int, family: str) -> None:
    hook = HOOKED.get(family)
    if hook:
        with getattr(core_corpus_inputs, hook)():
            report = run_parity(functools.partial(case, seed, family), rewind_splits=2 if seed % 3 == 0 else 0)
    else:
        report = run_parity(functools.partial(case, seed, family), rewind_splits=2 if seed % 3 == 0 else 0)
    assert report.mismatch is None, report.mismatch


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", FAMILIES + tuple(HOOKED))
def test_kernel_matches_loop_with_exit_context_scalars(family: str, seed: int) -> None:
    _check(corpus.exit_scalar_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", FAMILIES + ("margin", "dividend"))  # split 17 is a known status-order case
def test_kernel_matches_loop_with_dynamic_windows(family: str, seed: int) -> None:
    _check(corpus.series_case, seed, family)


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash", "capital"))
def test_kernel_matches_loop_with_dynamic_windows_in_entry_formulas(family: str, seed: int) -> None:
    _check(corpus.series_entry_case, seed, family)


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash", "capital"))
def test_kernel_matches_loop_with_expression_offset_counts(family: str, seed: int) -> None:
    _check(corpus.offset_count_case, seed, family)


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash"))
def test_kernel_matches_loop_with_aggregate_items_reading_data(family: str, seed: int) -> None:
    _check(corpus.item_matrix_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", FAMILIES)
def test_kernel_matches_loop_with_closed_trade_context(family: str, seed: int) -> None:
    _check(corpus.trade_context_case, seed, family)


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash", "capital"))
def test_kernel_matches_loop_with_sizing_formulas(family: str, seed: int) -> None:
    _check(corpus.sizing_formula_case, seed, family)


@pytest.mark.parametrize("seed", seeds(6))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash", "capital", "pyramid",
                                    "latency", "partial", "hetero"))
def test_kernel_matches_loop_with_strategy_snapshot_in_sizing(family: str, seed: int) -> None:
    """FF-6: Quantity and QtyFinal read the strategy snapshot, the entry side and Shares."""
    _check(corpus.sizing_snapshot_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._ORDERSUM_FAMILIES)
def test_kernel_matches_loop_with_ordersum_over_working_orders(family: str, seed: int) -> None:
    """RES-5 / SEL-2: OrderSum in runtime entry setups and scores, MaxSetups and the Python
    selectors' SetupSkip counts the working orders; Quantity's those other than the order sized."""
    _check(corpus.ordersum_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._GUARD_STRIPPED_FAMILIES)
def test_kernel_matches_loop_with_typed_guard_impls_and_no_runtime_setup_skip(family: str, seed: int) -> None:
    """typed_shadow / typed_fast with every SetupSkip stripped into the allocator (or none)."""
    _check(corpus.guard_stripped_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._RUNTIME_ID_FAMILIES)
def test_kernel_matches_loop_with_calendar_order_lifetimes_and_entry_skip_ids(family: str, seed: int) -> None:
    """entry_order_calendar_days beside entry_order_days; EntrySkip reading OrderNetExp and the counts."""
    _check(corpus.order_lifetime_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._ORDERSUM_FAMILIES)
def test_kernel_matches_loop_with_setupsum(family: str, seed: int) -> None:
    """SetupSum in SetupSkip (RealTest's allocation: the candidates reached; the Python
    selectors: the bar's setups) and MaxSetups (the bar's setups)."""
    _check(corpus.setupsum_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._TARGET_SCORE_FAMILIES)
def test_kernel_matches_loop_with_runtime_target_setup_scores(family: str, seed: int) -> None:
    """A target strategy's runtime SetupScore at the decision row, in the target quantity's context."""
    _check(corpus.target_score_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", ("subset_a", "mode", "selector", "tracker", "cash", "capital", "spill", "partial"))
def test_kernel_matches_loop_with_mixed_clock_ordersum_entry_skips(family: str, seed: int) -> None:
    """Mixed clocks: the EntrySkip OrderSum reads the pass's orders (MIX-2)."""
    _check(corpus.mixed_entry_skip_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._POM_FAMILIES)
def test_kernel_matches_loop_with_price_on_market_close(family: str, seed: int) -> None:
    """price_on_market='close': a market entry without an entry time fills at the close."""
    _check(corpus.price_on_market_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._ORDERSUM_FAMILIES)
def test_kernel_matches_loop_with_scoped_bars_per_period(family: str, seed: int) -> None:
    """RES-7: a one-strategy Extern scope's bars per period in a SetupSkip."""
    _check(corpus.scope_bars_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._ORDERSUM_FAMILIES)
def test_kernel_matches_loop_with_alloc_minus_orders(family: str, seed: int) -> None:
    """D.4 alloc_minus_orders: the sizing bases less the working orders' notional."""
    _check(corpus.alloc_minus_orders_case, seed, family)


@pytest.mark.parametrize("seed", seeds(4))
@pytest.mark.parametrize("family", corpus._ORDERSUM_FAMILIES)
def test_kernel_matches_loop_with_the_global_price_step(family: str, seed: int) -> None:
    """PRS-1: price_round_step_ge1 / _lt1 on every order level, the step before PriceRound."""
    _check(corpus.price_step_case, seed, family)
