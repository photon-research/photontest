"""Bug 31: a misspelled fee model must not silently produce a free backtest.

`validate_photon_options` raised on an unrecognised `fee_model` under `strict` and otherwise
downgraded it to `'price_impact'`. Since a plain `run_backtest` is not strict here, passing
`fee_model="percent"` meant the driver parsed `'price_impact'`, commission was never charged, and
the run reported a plausible equity curve that was simply uncosted -- with nothing in the result
showing the setting had been discarded.

That was found by instrumenting the driver: it printed `fee_model='price_impact'` for a call that
passed `'percent'`. Two prior rounds of reasoning about this path reached the wrong conclusion.

Refused regardless of strictness, matching the futures `point_value` decision. Non-strict mode is
for tolerating imperfect data, not for rewriting an economic control.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.advanced_strategy import AdvancedStrategy
from photontest.engine.options import validate_photon_options
from photontest.engine.run import run_backtest


def _panel(bars: int = 30) -> pd.DataFrame:
    rows = [
        (pd.Timestamp("2024-01-01") + pd.Timedelta(days=i), "AAA",
         100 + i * 0.4, 101 + i * 0.4, 99 + i * 0.4, 100 + i * 0.4, 1e6)
        for i in range(bars)
    ]
    return (pd.DataFrame(rows, columns=["date", "symbol", "O", "H", "L", "C", "V"])
            .set_index(["date", "symbol"]).sort_index())


def _run(options: dict) -> dict:
    strategy = AdvancedStrategy(
        name="s", side="long", entry_setup="C > C[1]", exit_rule="bars_held >= 2",
        max_positions=1, qty_type="percent", quantity=0.9,
    )
    result = run_backtest([strategy], _panel(), initial_capital=100_000.0, options=options)
    return result[0] if isinstance(result, list) else result


def test_an_unknown_fee_model_is_refused_even_when_not_strict() -> None:
    with pytest.raises(ValueError, match="fee_model"):
        validate_photon_options({"fee_model": "percent"})


def test_a_full_backtest_refuses_it_too() -> None:
    """The end-to-end path is what actually silently produced a free backtest."""
    with pytest.raises(ValueError, match="fee_model"):
        _run({"fee_model": "percent", "commission_fixed": 50.0})


@pytest.mark.parametrize("model", ["price_impact", "commission"])
def test_the_valid_models_are_untouched(model: str) -> None:
    assert validate_photon_options({"fee_model": model})["fee_model"] == model


def test_the_default_is_unchanged() -> None:
    assert validate_photon_options({})["fee_model"] == "price_impact"


def test_costing_still_works_under_the_valid_model() -> None:
    """Guards the guard: refusing typos is worthless if real costs stopped applying."""
    free = float(_run({})["final_equity"])
    charged = float(_run({"fee_model": "commission", "commission_fixed": 50.0})["final_equity"])

    assert charged < free, "commission is no longer charged under the working configuration"


def _handlers(result) -> list[str]:
    """Warnings land in `engine_warning_details`, not as Python warnings.

    `run_backtest` wires the driver's warning sink into the result, so `pytest.warns` sees
    nothing. Checking the wrong channel is what made an earlier version of this guard look
    broken when it was working.
    """
    results = result if isinstance(result, list) else [result]
    return [
        str(event.get("handler", ""))
        for r in results
        for event in (r.get("engine_warning_details") or [])
    ]


def test_cost_options_under_the_wrong_model_are_refused() -> None:
    """Bug 31's second half. Reported (warning, uncosted run) until 2026-11-16; refused since L2, like an
    unknown fee_model, together with the per-strategy form of the same mistake."""
    with pytest.raises(ValueError, match="commission_fixed declared but fee_model is 'price_impact'"):
        _run({"commission_fixed": 50.0})
    with pytest.raises(ValueError, match="entry_fee_rate, exit_fee_rate declared"):
        _run({"commission_rate": 10.0})


def test_no_report_when_the_model_can_charge_them() -> None:
    """Guards the above against an unconditional warning."""
    handlers = _handlers(_run({"fee_model": "commission", "commission_fixed": 50.0}))

    assert "commission/engine_options_ignored" not in handlers, handlers


def test_no_report_when_no_costs_are_declared() -> None:
    handlers = _handlers(_run({}))

    assert "commission/engine_options_ignored" not in handlers, handlers


@pytest.mark.parametrize("bad", [-10.0, float("nan")])
def test_a_negative_or_nan_commission_rate_is_not_silently_zero(bad: float) -> None:
    """Codex finding 7, Tier 2.

    `commission_rate` is a legacy alias that sets both fee rates. It was the one cost input
    that never received the finite/non-negative check its target fields get: a negative value
    -- or NaN, which also fails `>= 0.0` -- fell through leaving both rates at zero, so a
    declared cost became no cost with nothing reported, even under `strict_exceptions`.
    """
    with pytest.raises(ValueError, match="commission_rate"):
        validate_photon_options(
            {"fee_model": "commission", "commission_rate": bad}, strict=True
        )


def test_a_valid_commission_rate_still_sets_both_fee_rates() -> None:
    """The alias must keep working -- the guard is on the invalid branch only."""
    resolved = validate_photon_options({"fee_model": "commission", "commission_rate": 12.0})

    assert resolved["entry_fee_rate"] == 12.0
    assert resolved["exit_fee_rate"] == 12.0


def test_fee_bps_under_the_commission_model_is_refused() -> None:
    """The reciprocal of the guard above: fee_bps is embedded in the fill price only under price_impact."""
    with pytest.raises(ValueError, match="fee_bps declared but fee_model is 'commission'"):
        _run({"fee_model": "commission", "fee_bps": 5.0})


def test_fee_bps_under_price_impact_is_not_reported() -> None:
    """It is charged there, so warning would be crying wolf."""
    handlers = _handlers(_run({"fee_model": "price_impact", "fee_bps": 5.0}))

    assert "commission/engine_options_ignored" not in handlers, handlers
