"""Strict localized P4-D account, carry, pyramid and cross-strategy slices."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.rust_core_reference import python_carry_reference  # noqa: F401

from photontest import AdvancedStrategy
from tests.test_rust_core_slice import _lifecycle_match

OPTIONS = dict(timeframe="1d", allocator_mode="realtest", selector_mode="realtest",
               liquidate_on_end=True, qty_round_step=0, working_orders_mode="creation_time", fee_model="commission", bar_core="off")


def _frame(closes=(100., 102., 104., 106., 108., 110., 112.)):
    dates = pd.bdate_range("2024-01-02", periods=len(closes))
    closes = np.asarray(closes)
    return pd.DataFrame(dict(O=np.r_[closes[0], closes[:-1]], H=closes + 2.,
                             L=np.minimum(np.r_[closes[0], closes[:-1]], closes) - 2., C=closes, V=1000.),
                        index=pd.MultiIndex.from_product([dates, ["S"]], names=["date", "symbol"]))


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("adds", [0, 1, 2])
def test_pyramid_adds_blend_costs_retain_entry_and_obey_lifetime_limit(side, adds):
    def build():
        return [AdvancedStrategy(name="P", side=side, entry_setup="BarNum <= 4", entry_time="next_open",
                 exit_rule="BarsHeld >= 4", qty_type="shares", quantity=10., allow_pyramid=True,
                 max_pyramid=adds, commission="if(IsExit, Shares * .01, .5)")]
    reference, _ = _lifecycle_match(build, _frame(), OPTIONS)
    trade = reference["trades"][0]
    assert trade["shares"] == 10. * (1 + adds)
    assert trade["entry_date"] == 1
    assert trade["entry_commission"] == .5 * (1 + adds)


@pytest.mark.parametrize("shared", [False, True])
def test_pyramid_affordability_reads_the_debited_cash_bucket(shared):
    def build():
        return [AdvancedStrategy(name="P", side="long", entry_setup="BarNum <= 3", entry_time="next_open",
                    exit_rule="False", qty_type="percent", quantity=.3, allow_pyramid=True,
                    max_pyramid=2, allocation=.1),
                AdvancedStrategy(name="Idle", side="long", entry_setup="False", exit_rule="False", allocation=.9)]
    reference, _ = _lifecycle_match(build, _frame(), {**OPTIONS, "shared_cash": shared})
    shares = reference[0]["trades"][0]["shares"]
    assert shares == 300. if not shared else shares > 300.


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize("shared", [False, True])
def test_funding_charges_post_trade_holdings_before_final_liquidation(side, shared):
    frame = _frame((100.,) * 5)
    frame["funding_rate"] = .001
    def build():
        return [AdvancedStrategy(name="F", side=side, entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="False", qty_type="shares", quantity=10.)]
    reference, _ = _lifecycle_match(build, frame, {**OPTIONS, "shared_cash": shared, "accrue_funding": True})
    assert reference["trades"][0]["pnl"] == 0.
    assert reference["equity_curve_alloc_net"][-1] == pytest.approx(100_000. + (-4. if side == "long" else 4.), rel=0, abs=1e-6)


def test_entry_skip_extern_shares_reads_other_strategy_live_position():
    def build():
        return [AdvancedStrategy(name="Leader", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="False", qty_type="shares", quantity=10.),
                AdvancedStrategy(name="Follower", side="long", entry_setup="True", entry_time="next_open",
                    entry_skip="Extern(@Leader, Shares) > 0", exit_rule="BarsHeld >= 1",
                    qty_type="shares", quantity=10.)]
    _lifecycle_match(build, _frame(), OPTIONS)


def test_combined_position_sum_filters_opposite_side_on_candidate_symbol():
    def build():
        return [AdvancedStrategy(name="Short", side="short", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="False", qty_type="shares", quantity=10.),
                AdvancedStrategy(name="Long", side="long", entry_setup="True", entry_time="next_open",
                    setup_skip="Combined(PositionSum(side < 0, symbol)) > 0", exit_rule="BarsHeld >= 1",
                    qty_type="shares", quantity=10.)]
    _lifecycle_match(build, _frame(), {**OPTIONS, "allow_opposite_same_sym": True})


def test_setup_skip_extern_shares_preserves_python_field_validation():
    from photontest.engine.rust.spec import run
    from photontest.engine.rust.dispatch import RustUnsupported
    from photontest.engine.run import run_backtest
    def build():
        return [AdvancedStrategy(name="A", side="long", entry_setup="True", exit_rule="False"),
                AdvancedStrategy(name="B", side="long", entry_setup="True", exit_rule="False",
                    setup_skip="Extern(@A, Shares) > 0")]
    with pytest.raises(RustUnsupported, match="SetupSkip Extern Shares is rejected by the Python field contract"):
        run(build(), _frame(), 100_000., OPTIONS)
    with pytest.raises(ValueError, match="setup_skip does not support runtime identifiers: fill_shares"):
        run_backtest(build(), _frame(), 100_000., {**OPTIONS, "core": "rust"})


def test_pyramid_default_fee_model_refuses_a_commission_formula():
    # A declared cost the fee model cannot charge is refused on both cores (L2, 2026-11-16).
    def build():
        return [AdvancedStrategy(name="P", side="long", entry_setup="True", entry_time="next_open",
            exit_rule="False", qty_type="shares", quantity=10., allow_pyramid=True,
            max_pyramid=1, commission=".5")]
    options = {key: value for key, value in OPTIONS.items() if key != "fee_model"}
    from photontest.engine.run import run_backtest
    for core in ("python", "rust"):
        with pytest.raises(ValueError, match="per-strategy commission is declared but fee_model"):
            run_backtest(build(), _frame(), 100_000., {**options, "core": core})


@pytest.mark.parametrize("runtime", [False, True])
@pytest.mark.parametrize("pyramid", [False, True])
def test_nonfinite_quantity_never_turns_into_a_cash_clipped_entry_or_add(runtime, pyramid):
    expression = "pow(10, 400)" + (" + 0 * equity" if runtime else "")
    if pyramid:
        expression = f"if(BarNum == 1, 10, {expression})"
    def build():
        return [AdvancedStrategy(name="Q", side="long", entry_setup="True", entry_time="next_open",
            exit_rule="False", qty_type="shares", quantity=10., quantity_expr=expression,
            allow_pyramid=pyramid, max_pyramid=2)]
    reference, candidate = _lifecycle_match(build, _frame(), OPTIONS)
    assert len(reference["trades"]) == int(pyramid)
    if pyramid:
        assert reference["trades"][0]["shares"] == 10.
    assert candidate.get("warning_events", []) == reference.get("warning_events", [])


@pytest.mark.parametrize("side", ["long", "short"])
def test_pyramid_sizing_reads_current_own_shares(side):
    def build():
        return [AdvancedStrategy(name="P", side=side, entry_setup="True", entry_time="next_open",
            exit_rule="False", qty_type="shares", quantity=10., allow_pyramid=True,
            max_pyramid=2, quantity_expr="if(fill_shares > 0, fill_shares, 10)")]
    reference, _ = _lifecycle_match(build, _frame((100.,) * 6), OPTIONS)
    assert reference["trades"][0]["shares"] == 40.


def _rust_fallback(build, frame, options):
    from photontest.engine.run import run_backtest
    from tests.engine_corpus import result_items

    out = run_backtest(build(), frame, 100_000.0, {**options, "core": "rust"})
    return next((row.get("core_fallback") for row in result_items(out) if row.get("core_fallback")), None)


def test_slippage_reading_bars_held_runs_on_rust():
    """C30 (W4.5): a Slippage formula reads BarsHeld (0 on an entry, the exit's bars held on an exit)."""
    def build():
        return [AdvancedStrategy(name="S", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="BarsHeld >= 1", qty_type="shares", quantity=10., slippage="if(IsExit, BarsHeld, 0)")]
    assert _rust_fallback(build, _frame(), OPTIONS) is None
    _lifecycle_match(build, _frame(), OPTIONS)


def test_funding_is_not_attributed_to_unallocated_cash():
    """Codex P4 review: unallocated cash holds no positions, so it carries no funding."""
    frame = _frame((100.,) * 5)
    frame["funding_rate"] = .01
    def build():
        return [AdvancedStrategy(name="A", side="long", entry_setup="BarNum == 1", entry_time="next_open",
                    exit_rule="False", qty_type="shares", quantity=1., allocation=.25),
                AdvancedStrategy(name="B", side="long", entry_setup="False", exit_rule="False", allocation=.25)]
    from photontest.engine.run import run_backtest
    out = run_backtest(build(), frame, 1000.0, {**OPTIONS, "accrue_funding": True, "core": "rust"})
    rows = {row["strategy_name"]: row for row in out}
    assert not any(row.get("core_fallback") for row in out)
    assert rows["UNALLOCATED_CASH"]["funding_cash_flow"] == 0.0
    assert rows["PORTFOLIO"]["funding_cash_flow"] == rows["A"]["funding_cash_flow"] != 0.0
