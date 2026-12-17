"""Owner decisions of 2026-10-02 (LOOP_DEFECTS.md, the 18 owner items): the combinations the
owner chose to refuse raise a clear error instead of running with silent, wrong behaviour.
Each test fails at the base (the run completes) and passes once the refusal is in place."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest import AdvancedStrategy
from photontest.engine.run import run_backtest

DATES = pd.bdate_range("2025-01-06", periods=8)


def _frame(symbols=("AAA", "BBB")) -> pd.DataFrame:
    rows = []
    for k, day in enumerate(DATES):
        for i, symbol in enumerate(symbols):
            px = 100.0 + k + i
            rows.append({"date": day, "symbol": symbol, "O": px, "H": px + 1.0, "L": px - 1.0,
                         "C": px + 0.5, "V": 1_000_000.0})
    frame = pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()
    frame.attrs.update(timeframe="1d")
    return frame


def _strategy(**kwargs) -> AdvancedStrategy:
    base = dict(name="S", side="long", entry_setup="C > 0", exit_rule="bars_held >= 2",
                max_positions=2, qty_type="shares", quantity=10.0)
    base.update(kwargs)
    return AdvancedStrategy(**base)


def _run(strategies, options=None):
    opts = {"selector_mode": "realtest", "bar_core": "off"}
    opts.update(options or {})
    return run_backtest(strategies, _frame(), 100_000.0, opts)


def test_nc7_fill_latency_with_next_close_entries_is_refused() -> None:
    """NC-7: a latent market NextClose entry used to fill at bar t+N's open (and NextClose
    stop/limit entries were not delayed at all)."""
    with pytest.raises(ValueError, match="fill_latency_bars.*next_close"):
        _run([_strategy(entry_time="next_close")], {"fill_latency_bars": 1})
    # either one alone still runs
    _run([_strategy(entry_time="next_close")])
    _run([_strategy(entry_time="next_open")], {"fill_latency_bars": 1})


def test_ao4_score_priority_with_runtime_setup_score_on_resting_orders_runs() -> None:
    """The fill_time resting-order pass read the -inf placeholder of a runtime SetupScore
    and was refused with working_order_priority='score'; with working orders counted from
    creation (the only mode since 0.10.0) every priority runs."""
    limit = dict(entry_limit="C * 0.995", setup_score="C + Extern(@combined, PositionSum(1))")
    _run([_strategy(**limit)], {"working_order_priority": "score"})
    _run([_strategy(entry_limit="C * 0.995", setup_score="C")], {"working_order_priority": "score"})
    _run([_strategy(**limit)], {"working_order_priority": "creation"})


@pytest.mark.parametrize("extra, strategy_kwargs", [
    ({}, {"allow_pyramid": True, "max_pyramid": 1}),
    ({"max_volume_participation": 0.001, "volume_overflow": "spill"}, {}),
    ({"fill_latency_bars": 1}, {}),
])
def test_beta5_beta_policy_with_unchecked_entry_paths_is_refused(extra, strategy_kwargs) -> None:
    """BETA-5: only allocator entries were beta-checked; pyramid adds, spill remainders and
    latency fills added beta exposure without a check."""
    policy = {"beta_policy": {"benchmark": "BBB", "lookback": 3, "min_periods": 2,
                              "max_gross_beta_exposure": 0.5}}
    with pytest.raises(ValueError, match="beta_policy does not support"):
        _run([_strategy(**strategy_kwargs)], {**policy, **extra})
    _run([_strategy()], policy)


def test_res6_setupsum_in_setup_score_is_the_running_count() -> None:
    """RES-6 part 2: RealTest's SetupSum inside SetupScore is a running count in symbol order
    that includes the setup being scored (jobs d45d803b, 89b59ec5). 543 P1-b6 (row 28) runs it
    so (tests/test_rust_runtime_scores_parity.py); inside Extern/Combined it stays refused."""
    trades = _run([_strategy(setup_score="IIF(SetupSum(1) == 2, 1, 0)", max_positions=1)])["trades"]
    # both symbols set up every bar: AAA counts 1 (score 0), BBB counts 2 (score 1); a whole-day count would tie
    assert trades and trades[0]["symbol"] == "BBB"
    with pytest.raises(ValueError, match="SetupSum inside Extern/Combined"):
        _run([_strategy(setup_score="Extern(@S, SetupSum(1))")])
    _run([_strategy(setup_score="C")])


@pytest.mark.parametrize("field, expr", [
    ("exit_rule", "select(bars_held == 4, 1, 0)"),
    ("exit_rule", "inlist(bars_held, 3, 4)"),
    ("exit_rule", "ROC(C, bars_held + 1) > 0"),
    ("quantity_expr", "select(Equity > 0, 10, 5)"),
    ("setup_skip", "select(PosCount > 1, 1, 0)"),
])
def test_ff1_runtime_formulas_the_scalar_evaluator_cannot_run_fail_at_compile(field, expr) -> None:
    """FF-1: these used to raise "Unknown function" at their first runtime evaluation, or never,
    when no bar reached the formula (here no entry ever happens)."""
    with pytest.raises(ValueError, match="runtime formula cannot evaluate"):
        _run([_strategy(entry_setup="C < 0", **{field: expr})])


def test_ff1_literal_period_indicators_still_run_in_runtime_formulas() -> None:
    _run([_strategy(exit_rule="ROC(C, 3) > 0 or bars_held >= 5")])
    _run([_strategy(exit_rule="RSI(2) > PercentRankN(5, RSI(2), 10) or bars_held >= 5")])


@pytest.mark.parametrize("key", ["cash_in_out", "fees_in_out"])
def test_mm13_cash_flows_passed_as_run_backtest_options_are_refused(key) -> None:
    """MM-13: cash flows belong in compiled matrices, never run_backtest options."""
    # f0b33670 rejects unread options at the strict allowlist before MM-13's specific guard.
    with pytest.raises(ValueError, match=f"Unknown photon option keys:.*{key}"):
        _run([_strategy()], {key: np.zeros(len(DATES))})
