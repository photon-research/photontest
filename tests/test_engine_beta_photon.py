from __future__ import annotations

import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine import run_backtest
from tests.engine_fixtures import make_ohlcv


def _strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="beta_diag",
        side="long",
        entry_setup="False",
        exit_rule="False",
        max_positions=1,
        qty_type="shares",
        quantity=1.0,
    )


def test_beta_policy_adds_diagnostics_without_changing_feature_off_schema() -> None:
    frame = make_ohlcv(n_bars=8, symbols=("AAA", "SPY"), seed=11)
    plain = run_backtest(_strategy(), frame, 100_000.0, {"engine": "photon"})
    configured = run_backtest(
        _strategy(),
        frame,
        100_000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "beta_policy": {
                "benchmark": "SPY",
                "lookback": 4,
                "min_periods": 2,
                "max_net_beta_exposure": 1.0,
            },
        },
    )

    assert "beta_policy_schema" not in plain
    assert configured["beta_policy_schema"] == "photontest.beta-policy.v1"
    assert len(configured["beta_exposure_series"]) == 8
    assert configured["beta_constraint_summary"]["constrained_order_count"] == 0
    assert configured["trades"] == plain["trades"]


def test_beta_policy_requires_benchmark_in_backtest_data() -> None:
    frame = make_ohlcv(n_bars=8, symbols=("AAA",), seed=11)

    try:
        run_backtest(
            _strategy(),
            frame,
            100_000.0,
            {
                "selector_mode": "realtest",
                "beta_policy": {"benchmark": "SPY", "max_net_beta_exposure": 1.0},
            },
        )
    except ValueError as exc:
        assert "benchmark 'SPY' is absent" in str(exc)
    else:
        raise AssertionError("missing beta benchmark must fail")


def test_beta_policy_constrains_ordinary_strategy_entries() -> None:
    frame = make_ohlcv(n_bars=8, symbols=("AAA", "SPY"), seed=11)
    strategy = AdvancedStrategy(
        name="beta_entry",
        side="long",
        entry_setup="C > 0",
        exit_rule="False",
        max_positions=1,
        qty_type="shares",
        quantity=1_000.0,
    )
    base_policy = {
        "benchmark": "SPY",
        "lookback": 4,
        "min_periods": 2,
        "overrides": {"AAA": 2.0},
    }

    constrained = run_backtest(
        strategy,
        frame,
        100_000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "beta_policy": {**base_policy, "max_net_beta_exposure": 0.001},
        },
    )
    permissive = run_backtest(
        strategy,
        frame,
        100_000.0,
        {
            "engine": "photon",
            "selector_mode": "realtest",
            "beta_policy": {**base_policy, "max_net_beta_exposure": 10.0},
        },
    )

    assert constrained["beta_exposure_series"][-1]["gross_beta_exposure"] == 0.0
    assert permissive["beta_exposure_series"][-1]["gross_beta_exposure"] > 0.0
    assert constrained["beta_constraint_summary"]["constrained_order_count"] > 0


def test_beta_policy_does_not_silently_replace_explicit_selector_mode() -> None:
    frame = make_ohlcv(n_bars=8, symbols=("AAA", "SPY"), seed=11)

    with pytest.raises(ValueError, match="requires explicit selector_mode='realtest'"):
        run_backtest(
            _strategy(),
            frame,
            100_000.0,
            {
                "selector_mode": "sequential",
                "beta_policy": {
                    "benchmark": "SPY",
                    "lookback": 4,
                    "min_periods": 2,
                    "max_net_beta_exposure": 1.0,
                },
            },
        )

    with pytest.raises(ValueError, match="requires explicit selector_mode='realtest'"):
        run_backtest(
            _strategy(),
            frame,
            100_000.0,
            {
                "min_free_cash": 1_000.0,
                "beta_policy": {
                    "benchmark": "SPY",
                    "lookback": 4,
                    "min_periods": 2,
                    "max_net_beta_exposure": 1.0,
                },
            },
        )


def test_next_open_target_beta_uses_the_prior_decision_bar(monkeypatch) -> None:
    from photontest.engine.beta_policy import BetaCalculation

    calls: list[tuple[int, str]] = []
    original = BetaCalculation.row_for_decision

    def recording_row(self, decision_index, *, execution_boundary, post_close=False):
        calls.append((int(decision_index), str(execution_boundary)))
        return original(
            self,
            decision_index,
            execution_boundary=execution_boundary,
            post_close=post_close,
        )

    monkeypatch.setattr(BetaCalculation, "row_for_decision", recording_row)
    frame = make_ohlcv(n_bars=6, symbols=("AAA", "SPY"), seed=12)
    strategy = AdvancedStrategy(
        name="target",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        quantity_expr="0.1",
        qty_type="weight",
        entry_time="next_open",
        exit_time="next_open",
    )

    run_backtest(
        strategy,
        frame,
        100_000.0,
        {
            "selector_mode": "realtest",
            "beta_policy": {
                "benchmark": "SPY",
                "lookback": 3,
                "min_periods": 2,
                "max_net_beta_exposure": 1.0,
                "overrides": {"AAA": 1.0},
            }
        },
    )

    assert calls
    assert calls[0] == (0, "next_open")


def test_tracker_positions_do_not_become_account_beta_exposure() -> None:
    frame = make_ohlcv(n_bars=8, symbols=("AAA", "SPY"), seed=11)
    tracker = AdvancedStrategy(
        name="shadow_beta", is_tracker=True, side="long",
        entry_setup="C > 0", exit_rule="BarsHeld >= 2", max_positions=1,
        qty_type="shares", quantity=10.,
    )
    result = run_backtest(
        tracker, frame, 100_000.,
        {"selector_mode": "realtest", "beta_policy": {
            "benchmark": "SPY", "lookback": 4, "min_periods": 2,
            "overrides": {"AAA": 2.0}, "max_net_beta_exposure": 10.,
        }},
    )
    assert result["trades"]
    assert all(row["gross_beta_exposure"] == 0. for row in result["beta_exposure_series"])
    assert all(row["net_beta_exposure"] == 0. for row in result["beta_exposure_series"])



def _beta_book_run(frame, options: dict) -> dict:
    strategy = AdvancedStrategy(
        name="b", side="long", entry_setup="C > 0", exit_rule="BarsHeld >= 2", max_positions=3,
        qty_type="percent", quantity=0.3,
    )
    return run_backtest(strategy, frame, 100_000.0, {"engine": "photon", "selector_mode": "realtest", **options})


_BOOK_POLICY = {"benchmark": "SPY", "lookback": 4, "min_periods": 2}




def test_lower_case_symbols_find_their_betas() -> None:
    # the policy upper-cases its symbols; lower-case runtime symbols once got no beta, so
    # every candidate was blocked as missing
    frame = make_ohlcv(n_bars=30, symbols=("AAA", "BBB", "CCC", "SPY"), seed=5)
    low = frame.rename(index=lambda s: s.lower() if isinstance(s, str) and s != "SPY" else s, level=1)
    policy = {**_BOOK_POLICY, "max_net_beta_exposure": 5.0}
    upper = _beta_book_run(frame, {"beta_policy": policy})
    lower = _beta_book_run(low, {"beta_policy": policy})
    assert lower["beta_constraint_summary"] == upper["beta_constraint_summary"]
    assert len(lower["trades"]) == len(upper["trades"])


@pytest.mark.parametrize("selector", [None, "sequential", "turns", "global"])
def test_direct_simulation_refuses_beta_with_a_non_realtest_selector(selector):
    import numpy as np
    from photontest.engine.beta_policy import BetaCalculation, BetaPolicy
    from photontest.engine.compiler import compile_portfolio
    from photontest.engine.driver import run_simulation

    mats = {key: np.full((4, 1), 10.0) for key in ("O", "H", "L", "C")}
    portfolio = compile_portfolio([_strategy()], mats, options={}, initial_capital=1000.0)
    portfolio.beta_calculation = BetaCalculation(
        BetaPolicy(benchmark="SPY", lookback=2, min_periods=2, max_net_beta_exposure=1.0),
        symbols=("SPY",), dates=tuple(range(4)),
        values=np.ones((4, 1)), sources=np.full((4, 1), "override", dtype=object),
    )
    kwargs = {} if selector is None else {"selector_mode": selector}
    with pytest.raises(ValueError, match="requires explicit selector_mode='realtest'"):
        run_simulation(portfolio, **kwargs)
