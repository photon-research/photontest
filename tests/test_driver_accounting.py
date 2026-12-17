"""Direct-call unit tests for extracted equity-at-price accounting (WS5.2).

equity_at_px(state, px, sides, exclude_mask=None) returns
state.cash[0] + nansum(sides[:,None] * state.shares * px[None,:]).
These tests pin the identity exactly; the public-run smoke at the bottom is a
secondary end-to-end guard only.
"""

from __future__ import annotations

import numpy as np
import pytest

from photontest.engine import driver_accounting
from photontest.engine.driver_accounting import (
    compute_exposure_group_values,
    equity_at_px,
    scale_exposure_caps,
    strategy_drawdown_pct,
)


class _State:
    """Minimal stand-in exposing the two attrs equity_at_px reads."""

    def __init__(self, shares: np.ndarray, cash: float):
        self.shares = np.asarray(shares, dtype=float)
        self.cash = np.asarray([cash], dtype=float)


def test_equity_at_px_single_long():
    st = _State([[2.0]], cash=100.0)  # 1 strat, 1 symbol
    eq = equity_at_px(st, px=np.array([50.0]), sides=np.array([1]))
    assert eq == 100.0 + 1 * 2.0 * 50.0  # 200.0


def test_equity_at_px_single_short_subtracts():
    st = _State([[2.0]], cash=100.0)
    eq = equity_at_px(st, px=np.array([50.0]), sides=np.array([-1]))
    assert eq == 100.0 + (-1) * 2.0 * 50.0  # 0.0


def test_equity_at_px_multi_symbol_multi_strat():
    shares = np.array(
        [
            [1.0, 3.0],  # strat 0 long
            [2.0, 0.0],  # strat 1 short
        ]
    )
    st = _State(shares, cash=1000.0)
    px = np.array([10.0, 20.0])
    sides = np.array([1, -1])
    expected = 1000.0 + (1 * (1 * 10 + 3 * 20)) + (-1 * (2 * 10 + 0 * 20))
    assert equity_at_px(st, px=px, sides=sides) == expected


def test_equity_at_px_excludes_masked_tracker():
    shares = np.array([[1.0], [5.0]])
    st = _State(shares, cash=0.0)
    px = np.array([10.0])
    sides = np.array([1, 1])
    mask = np.array([False, True])  # exclude strat 1 (E.4 tracker)
    assert (
        equity_at_px(st, px=px, sides=sides, exclude_mask=mask) == 0.0 + 1 * 1.0 * 10.0
    )


def test_equity_at_px_nan_price_is_nansummed():
    # NaN mark on one symbol must be treated as 0 contribution (nansum), not NaN equity.
    shares = np.array([[1.0, 1.0]])
    st = _State(shares, cash=100.0)
    px = np.array([np.nan, 20.0])
    sides = np.array([1])
    assert equity_at_px(st, px=px, sides=sides) == 100.0 + 20.0


def test_strategy_drawdown_pct_preserves_driver_formula_and_peak_guard():
    assert strategy_drawdown_pct(
        strategy_equity=80.0, strategy_equity_peak=100.0
    ) == pytest.approx(0.2)
    assert strategy_drawdown_pct(
        strategy_equity=110.0, strategy_equity_peak=100.0
    ) == pytest.approx(-0.1)
    assert strategy_drawdown_pct(strategy_equity=50.0, strategy_equity_peak=0.0) == 0.0






def test_compute_exposure_group_values_aggregates_active_member_positions():
    active = np.array(
        [
            [True, False],
            [True, True],
            [True, True],
        ],
        dtype=np.bool_,
    )
    shares = np.array(
        [
            [2.0, 9.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype=np.float64,
    )
    prices = np.array([10.0, 20.0], dtype=np.float64)
    sides = np.array([1, -1, 1], dtype=np.int32)
    group_members = np.array(
        [
            [True, True, False],
            [False, True, True],
        ],
        dtype=np.bool_,
    )

    long_values, short_values = compute_exposure_group_values(
        active=active,
        shares=shares,
        prices=prices,
        sides=sides,
        group_members=group_members,
        tracker_mask=None,
    )

    assert long_values.tolist() == [20.0, 170.0]
    assert short_values.tolist() == [-110.0, -110.0]


def test_compute_exposure_group_values_skips_tracker_strategies():
    active = np.ones((2, 1), dtype=np.bool_)
    shares = np.array([[2.0], [3.0]], dtype=np.float64)
    prices = np.array([10.0], dtype=np.float64)
    sides = np.array([1, 1], dtype=np.int32)
    group_members = np.array([[True, True]], dtype=np.bool_)
    tracker_mask = np.array([False, True], dtype=np.bool_)

    long_values, short_values = compute_exposure_group_values(
        active=active,
        shares=shares,
        prices=prices,
        sides=sides,
        group_members=group_members,
        tracker_mask=tracker_mask,
    )

    assert long_values.tolist() == [20.0]
    assert short_values.tolist() == [0.0]


def test_scale_exposure_caps_leaves_absolute_caps_unchanged():
    assert scale_exposure_caps(
        max_long=10.0,
        max_short=20.0,
        min_net=-30.0,
        max_net=30.0,
        max_gross=40.0,
        equity_reference=np.nan,
        use_weight_exposure=False,
    ) == (10.0, 20.0, -30.0, 30.0, 40.0)


def test_scale_exposure_caps_multiplies_weight_caps_by_finite_equity():
    assert scale_exposure_caps(
        max_long=0.25,
        max_short=0.30,
        min_net=-0.10,
        max_net=0.10,
        max_gross=0.50,
        equity_reference=2000.0,
        use_weight_exposure=True,
    ) == (500.0, 600.0, -200.0, 200.0, 1000.0)


@pytest.mark.parametrize("equity_reference", [0.0, np.nan, np.inf, -np.inf])
def test_scale_exposure_caps_uses_one_for_invalid_or_zero_weight_equity(
    equity_reference: float,
):
    assert scale_exposure_caps(
        max_long=0.25,
        max_short=0.30,
        min_net=-0.10,
        max_net=0.10,
        max_gross=0.50,
        equity_reference=equity_reference,
        use_weight_exposure=True,
    ) == (0.25, 0.30, -0.10, 0.10, 0.50)


def test_exposure_caps_breached_ignores_nonfinite_caps_and_allows_within_caps():
    assert not driver_accounting.exposure_caps_breached(
        long_value=80.0,
        short_value=-30.0,
        max_long=np.inf,
        max_short=np.nan,
        min_net=-60.0,
        max_net=60.0,
        max_gross=120.0,
        net_change=10.0,
    )


@pytest.mark.parametrize(
    "long_value, short_value, max_long, max_short, min_net, max_net, max_gross, net_change",
    [
        (101.0, 0.0, 100.0, np.inf, -np.inf, np.inf, np.inf, 1.0),
        (0.0, -51.0, np.inf, 50.0, -np.inf, np.inf, np.inf, -1.0),
        (10.0, -80.0, np.inf, np.inf, -60.0, np.inf, np.inf, -1.0),
        (90.0, -20.0, np.inf, np.inf, -np.inf, 60.0, np.inf, 1.0),
        (80.0, -31.0, np.inf, np.inf, -np.inf, np.inf, 110.0, 1.0),
    ],
)
def test_exposure_caps_breached_detects_each_cap_dimension(
    long_value: float,
    short_value: float,
    max_long: float,
    max_short: float,
    min_net: float,
    max_net: float,
    max_gross: float,
    net_change: float,
):
    assert driver_accounting.exposure_caps_breached(
        long_value=long_value,
        short_value=short_value,
        max_long=max_long,
        max_short=max_short,
        min_net=min_net,
        max_net=max_net,
        max_gross=max_gross,
        net_change=net_change,
    )


@pytest.mark.parametrize("min_net, max_net, net_change", [(-60.0, np.inf, 5.0), (-np.inf, 60.0, -5.0)])
def test_exposure_caps_breached_never_blocks_a_trade_toward_the_net_band(min_net, max_net, net_change):
    # One-sided net band (owner decision 2026-11-15): net is outside the band, but the trade moves it back.
    long_value, short_value = (10.0, -80.0) if net_change > 0 else (90.0, -20.0)
    assert not driver_accounting.exposure_caps_breached(
        long_value=long_value, short_value=short_value, max_long=np.inf, max_short=np.inf,
        min_net=min_net, max_net=max_net, max_gross=np.inf, net_change=net_change)


def test_exposure_group_cap_breach_reason_allows_within_or_unbounded_caps():
    assert (
        driver_accounting.exposure_group_cap_breach_reason(
            current_long=80.0,
            current_short=-30.0,
            added_value=10.0,
            max_long=np.inf,
            max_short=np.nan,
            max_net=70.0,
            max_gross=130.0,
        )
        is None
    )


@pytest.mark.parametrize(
    "current_long, current_short, added_value, caps, expected_reason",
    [
        (80.0, -20.0, 25.0, (100.0, np.inf, np.inf, np.inf), "long"),
        (80.0, -20.0, -35.0, (np.inf, 50.0, np.inf, np.inf), "short"),
        (80.0, -20.0, 25.0, (np.inf, np.inf, 80.0, np.inf), "net"),
        (80.0, -20.0, -15.0, (np.inf, np.inf, np.inf, 110.0), "gross"),
    ],
)
def test_exposure_group_cap_breach_reason_reports_first_breached_dimension(
    current_long: float,
    current_short: float,
    added_value: float,
    caps: tuple[float, float, float, float],
    expected_reason: str,
):
    assert (
        driver_accounting.exposure_group_cap_breach_reason(
            current_long=current_long,
            current_short=current_short,
            added_value=added_value,
            max_long=caps[0],
            max_short=caps[1],
            max_net=caps[2],
            max_gross=caps[3],
        )
        == expected_reason
    )


def test_apply_exposure_group_added_value_updates_member_long_buckets_only():
    long_values = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    short_values = np.array([-1.0, -2.0, -3.0], dtype=np.float64)
    group_members = np.array(
        [
            [True, False],
            [False, True],
            [True, True],
        ],
        dtype=np.bool_,
    )

    driver_accounting.apply_exposure_group_added_value(
        long_values=long_values,
        short_values=short_values,
        group_members=group_members,
        strategy_index=0,
        added_value=5.0,
    )

    assert long_values.tolist() == [15.0, 20.0, 35.0]
    assert short_values.tolist() == [-1.0, -2.0, -3.0]


def test_apply_exposure_group_added_value_updates_member_short_buckets_only():
    long_values = np.array([10.0, 20.0, 30.0], dtype=np.float64)
    short_values = np.array([-1.0, -2.0, -3.0], dtype=np.float64)
    group_members = np.array(
        [
            [True, False],
            [False, True],
            [True, True],
        ],
        dtype=np.bool_,
    )

    driver_accounting.apply_exposure_group_added_value(
        long_values=long_values,
        short_values=short_values,
        group_members=group_members,
        strategy_index=1,
        added_value=-7.0,
    )

    assert long_values.tolist() == [10.0, 20.0, 30.0]
    assert short_values.tolist() == [-1.0, -9.0, -10.0]


def test_equity_at_px_public_run_smoke():
    # Secondary end-to-end guard: the public result equity stays finite/positive.
    import pandas as pd
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine.run import run_backtest

    d = pd.date_range("2020-01-01", periods=8, freq="D", name="date")
    df = pd.DataFrame(
        {"O": 100.0, "H": 101.0, "L": 99.0, "C": 100.0, "V": 1e6}, index=d
    )
    df["symbol"] = "AAA"
    df = df.reset_index().set_index(["date", "symbol"]).sort_index()
    strat = AdvancedStrategy(
        name="s",
        side="long",
        entry_setup="C > 0",
        exit_rule="bars_held >= 50",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )
    out = run_backtest([strat], df, initial_capital=1000.0)
    res = out[0] if isinstance(out, list) else out
    assert np.isfinite(res["final_equity"]) and res["final_equity"] > 0
