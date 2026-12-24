"""G-2: a declared contract multiplier must be applied, or the run must refuse.

`resolve_account_capabilities` validates a finite positive per-symbol `point_value` whenever
the account model requires one, assigns it to a local, and **never returns it**. The engine
prices every contract with a single scalar (`options["point_value"]`, default `1.0`).

So a user doing exactly what the financial-realism matrix asks — declaring the ES multiplier
of 50 in `instrument_metadata_by_symbol` — ran futures at **one dollar a point**, silently,
across sizing, exposure, marks, PnL and financing. The live allocator honours the same dict,
so backtest and live disagreed on one config.

There is deliberately **no test asserting the 1.0 fallback**: that would pin the defect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.run import run_backtest

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _panel(symbol: str = "ES", bars: int = 40) -> pd.DataFrame:
    rows = []
    for i in range(bars):
        c = 4000.0 + np.sin(i / 3.0) * 40.0 + i * 2.0
        rows.append(
            (pd.Timestamp("2021-01-01") + pd.Timedelta(days=i), symbol,
             c - 2.0, c + 6.0, c - 6.0, c, 1_000_000.0)
        )
    return (
        pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
        .set_index(["date", "symbol"]).sort_index()
    )


def _strategy() -> AdvancedStrategy:
    return AdvancedStrategy(
        name="fut", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=1, qty_type="percent", quantity=0.2,
    )


def test_a_per_symbol_point_value_mapping_is_refused_not_coerced() -> None:
    """A Mapping is a capability request, never a typo.

    It previously fell into the float() except-arm, warned, and became 1.0 — so the engine
    quietly mispriced every contract by the multiplier the user had just declared.
    """
    from photontest.engine.options import validate_photon_options

    with pytest.raises(TypeError, match="per-symbol mapping"):
        validate_photon_options({"point_value": {"ES": 50.0}})


def test_declared_multiplier_that_conflicts_with_an_explicit_scalar_stops_the_run() -> None:
    """Declaring 50 next to an explicit scalar 1.0 is a contradiction: refused, not silently priced either way."""
    with pytest.raises(ValueError, match="conflicts with"):
        run_backtest(
            [_strategy()], _panel(), initial_capital=1_000_000.0,
            options={
                "account_model": "usd_futures_margin",
                "asset_class": "futures",
                "instrument_metadata_by_symbol": {
                    "ES": {"point_value": 50.0, "currency": "USD"}
                },
                # An explicit incompatible scalar must remain a refusal.
                "point_value": 1.0,
            },
        )


def test_a_declared_multiplier_applies_without_a_scalar() -> None:
    """Stage 4a: the declared 50 is applied on every path (the scalar is the value of undeclared symbols)."""
    def final(options) -> float:
        result = run_backtest([_strategy()], _panel(), initial_capital=1_000_000.0, options={
            "account_model": "usd_futures_margin", "asset_class": "futures",
            "instrument_metadata_by_symbol": {"ES": {"point_value": 50.0, "currency": "USD"}}, **options})
        result = result[0] if isinstance(result, list) else result
        return float(result["equity_curve"][-1])

    assert final({}) == final({"point_value": 50.0})


def test_a_matching_scalar_is_accepted() -> None:
    """The guard must not block a correctly-configured homogeneous book."""
    result = run_backtest(
        [_strategy()], _panel(), initial_capital=1_000_000.0,
        options={
            "account_model": "usd_futures_margin",
            "asset_class": "futures",
            "point_value": 50.0,
            "instrument_metadata_by_symbol": {
                "ES": {"point_value": 50.0, "currency": "USD"}
            },
        },
    )
    result = result[0] if isinstance(result, list) else result
    curve = result.get("equity_curve") or []

    assert curve and all(np.isfinite(curve)), "a correctly configured futures run failed"


def _run_with(pv: float, *, qty_type: str, quantity: float) -> float:
    strat = AdvancedStrategy(
        name="fut", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 3",
        max_positions=1, qty_type=qty_type, quantity=quantity,
    )
    res = run_backtest(
        [strat], _panel(), initial_capital=1_000_000.0,
        options={
            "account_model": "usd_futures_margin", "asset_class": "futures",
            "point_value": pv,
            "instrument_metadata_by_symbol": {
                "ES": {"point_value": pv, "currency": "USD"}
            },
        },
    )
    res = res[0] if isinstance(res, list) else res
    return float((res.get("equity_curve") or [np.nan])[-1])


def test_the_multiplier_changes_economics_under_fixed_contract_sizing() -> None:
    """Proof the scalar is load-bearing, so the guard protects something real."""
    one = _run_with(1.0, qty_type="shares", quantity=10)
    fifty = _run_with(50.0, qty_type="shares", quantity=10)

    assert np.isfinite(one) and np.isfinite(fifty)
    assert one != pytest.approx(fifty, rel=1e-9), (
        "point_value had no effect even at a fixed contract count; the guard would be "
        "protecting nothing"
    )


def test_the_multiplier_is_neutral_under_percent_sizing_and_that_is_correct() -> None:
    """Recorded because it is counter-intuitive and shaped this test file.

    Sizing by percent of equity makes the multiplier cancel: a 50x contract buys 1/50 as many
    units for the same notional, and each unit earns 50x. So an equity-percent futures
    backtest is unaffected by getting the multiplier wrong, while a fixed-contract-count one
    is wrong by the full factor. That is precisely why the guard refuses rather than warns —
    whether the mistake is visible depends on the sizing mode, so it cannot be left to the
    user to notice.
    """
    one = _run_with(1.0, qty_type="percent", quantity=0.2)
    fifty = _run_with(50.0, qty_type="percent", quantity=0.2)

    assert one == pytest.approx(fifty, rel=1e-9)
