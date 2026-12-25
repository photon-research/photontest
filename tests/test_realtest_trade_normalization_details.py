from __future__ import annotations

import pandas as pd
import pytest

from photontest.realtest_evaluation import (
    normalize_photontest_trades_from_results,
    normalize_realtest_trades,
)


def test_normalize_realtest_trades_preserves_price_quantity_and_fraction() -> None:
    raw = pd.DataFrame(
        [
            {
                "Trade": "00012",
                "Strategy": "Probe",
                "Symbol": "AAA",
                "Side": "Long",
                "DateIn": "1/2/24",
                "QtyIn": "12.5",
                "PriceIn": "10.00",
                "DateOut": "1/3/24",
                "QtyOut": "12.5",
                "PriceOut": "11.00",
                "Reason": "exit rule",
                "Bars": "1",
                "Profit": "$12.50",
                "Fraction": "3.25%",
                "Size": "$125.00",
            }
        ]
    )

    normalized = normalize_realtest_trades(raw)
    row = normalized.iloc[0]

    assert row["trade_num"] == 12
    assert row["qty_in"] == pytest.approx(12.5)
    assert row["entry_price"] == pytest.approx(10.0)
    assert row["exit_price"] == pytest.approx(11.0)
    assert row["fraction"] == pytest.approx(0.0325)
    assert row["size"] == pytest.approx(125.0)
    assert row["reason"] == "exit rule"


def test_a_realtest_profit_that_is_no_number_is_refused_not_counted_as_zero() -> None:
    trade = {"Strategy": "Probe", "Symbol": "AAA", "Side": "Long", "DateIn": "1/2/24", "DateOut": "1/3/24", "Profit": "1.2.3"}
    with pytest.raises(ValueError, match="1 trades of the RealTest tradelist have a Profit that is no number"):
        normalize_realtest_trades(pd.DataFrame([trade, {**trade, "Profit": "($5.00)"}]))
    skip = {**trade, "Side": "Skip Long", "DateOut": "n/a", "Profit": ""}
    assert normalize_realtest_trades(pd.DataFrame([{**trade, "Profit": "($5.00)"}, skip]))["pnl"].tolist() == [-5.0]


def test_normalize_photontest_trades_preserves_sizing_diagnostics() -> None:
    results = [
        {
            "strategy_name": "Probe",
            "trades": [
                {
                    "symbol": "AAA",
                    "side": "long",
                    "entry_date": 5,
                    "exit_date": 6,
                    "entry_price": 10.0,
                    "exit_price": 12.0,
                    "raw_entry_price": 9.9,
                    "raw_exit_price": 12.1,
                    "shares": 25.0,
                    "qty_in": 25.0,
                    "qty_out": 25.0,
                    "allocation_basis": 5000.0,
                    "fraction": 0.05,
                    "point_value": 1.0,
                    "slippage": -5.0,
                    "pnl": 50.0,
                }
            ],
        }
    ]

    normalized = normalize_photontest_trades_from_results(results)
    row = normalized.iloc[0]

    assert row["shares"] == pytest.approx(25.0)
    assert row["entry_price"] == pytest.approx(10.0)
    assert row["raw_entry_price"] == pytest.approx(9.9)
    assert row["allocation_basis"] == pytest.approx(5000.0)
    assert row["fraction"] == pytest.approx(0.05)
    assert row["slippage"] == pytest.approx(-5.0)


def test_normalize_photontest_trades_uses_explicit_funding_inclusive_pnl() -> None:
    results = [
        {
            "strategy_name": "Probe",
            "trades": [
                {
                    "symbol": "AAA",
                    "side": "long",
                    "entry_date": 5,
                    "exit_date": 6,
                    "pnl": 50.0,
                    "pnl_incl_funding": 47.5,
                    "funding_accrual": -2.5,
                    "entry_commission": 0.4,
                    "exit_commission": 0.6,
                    "entry_kind": "limit",
                    "exit_kind": "rule",
                    "partial": False,
                }
            ],
        }
    ]

    gross = normalize_photontest_trades_from_results(results)
    funding_inclusive = normalize_photontest_trades_from_results(
        results,
        pnl_field="pnl_incl_funding",
    )

    assert gross.iloc[0]["pnl"] == pytest.approx(50.0)
    assert funding_inclusive.iloc[0]["pnl"] == pytest.approx(47.5)
    assert funding_inclusive.iloc[0]["pnl_before_funding"] == pytest.approx(50.0)
    assert funding_inclusive.iloc[0]["funding_accrual"] == pytest.approx(-2.5)
    assert funding_inclusive.iloc[0]["entry_commission"] == pytest.approx(0.4)
    assert funding_inclusive.iloc[0]["exit_commission"] == pytest.approx(0.6)
    assert funding_inclusive.iloc[0]["total_commission"] == pytest.approx(1.0)
    assert funding_inclusive.iloc[0]["entry_kind"] == "limit"
    assert funding_inclusive.iloc[0]["exit_kind"] == "rule"
    assert bool(funding_inclusive.iloc[0]["partial"]) is False
