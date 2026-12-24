from __future__ import annotations

from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategy_from_config,
    validate_portfolio_config,
)
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.pts_parser import parse_pts
from photontest.pts_writer import write_pts
from photontest.engine.options import validate_photon_options
from photontest.config_schema import validate_portfolio_dict
import pytest


def test_target_strategy_accepts_signed_weight_formula_without_order_rules() -> None:
    strategy = StrategyConfig(
        name="allocator",
        position_mode="target",
        side="long",
        entry_setup="",
        exit_rule="",
        qty_type="weight",
        quantity_expr="-0.25",
        entry_time="next_open",
        exit_time="next_open",
    )
    config = PortfolioConfig(name="targets", strategies=[strategy])

    result = validate_portfolio_config(config)

    assert result["valid"], result["errors"]
    built = build_advanced_strategy_from_config(strategy)
    assert built.position_mode == "target"
    assert built.qty_type == "weight"
    assert built.quantity_expr == "-0.25"


def test_target_strategy_requires_explicit_formula_and_matching_timing() -> None:
    missing_formula = StrategyConfig(
        name="missing",
        position_mode="target",
        entry_setup="",
        exit_rule="",
        entry_time="next_open",
        exit_time="next_open",
    )
    mismatched = StrategyConfig(
        name="mismatched",
        position_mode="target",
        entry_setup="",
        exit_rule="",
        quantity_expr="0.25",
        entry_time="this_close",
        exit_time="next_open",
    )

    result = validate_portfolio_config(
        PortfolioConfig(name="invalid-targets", strategies=[missing_formula, mismatched])
    )

    assert not result["valid"]
    assert any("quantity_expr is required" in error for error in result["errors"])
    assert any("entry_time and exit_time must match" in error for error in result["errors"])


def test_default_orders_mode_does_not_change_serialized_strategy_shape() -> None:
    strategy = StrategyConfig(name="ordinary")

    serialized = strategy.to_dict()

    assert "position_mode" not in serialized


def test_pts_round_trip_lowers_target_policy_to_canonical_engine_options() -> None:
    config = PortfolioConfig(
        name="targets",
        strategies=[
            StrategyConfig(
                name="allocator",
                position_mode="target",
                entry_setup="",
                exit_rule="",
                qty_type="weight",
                quantity_expr="0.25",
                entry_time="next_open",
                exit_time="next_open",
            )
        ],
        engine_options={
            "target_policy": {
                "min_delta_weight": 0.005,
                "min_trade_value": 250.0,
            },
            "max_symbol_exposure": 0.25,
        },
    )

    text = write_pts(config)
    parsed, notes = parse_pts(text)

    assert not [note for note in notes if note.level == "error"]
    assert "PositionMode: Target" in text
    assert "TargetMinDeltaWeight: 0.005" in text
    assert "TargetMinTradeValue: 250" in text
    assert "MaxSymbolExposure: 0.25" in text
    assert parsed["strategies"][0]["position_mode"] == "target"
    assert parsed["strategies"][0]["qty_type"] == "weight"
    assert parsed["strategies"][0]["quantity_expr"] == "0.25"
    assert "quantity" not in parsed["strategies"][0]
    assert parsed["engine_options"]["target_policy"] == {
        "min_delta_weight": 0.005,
        "min_trade_value": 250.0,
    }
    assert parsed["engine_options"]["max_symbol_exposure"] == 0.25


def test_target_policy_options_are_small_and_fail_closed() -> None:
    normalized = validate_photon_options(
        {
            "target_policy": {
                "min_delta_weight": 0.005,
                "min_trade_value": 250,
            },
            "max_symbol_exposure": 0.25,
        }
    )
    assert normalized["target_policy"] == {
        "min_delta_weight": 0.005,
        "min_trade_value": 250.0,
    }
    assert normalized["max_symbol_exposure"] == 0.25

    with pytest.raises(ValueError, match="unknown key"):
        validate_photon_options({"target_policy": {"turnover_budget": 0.1}})
    with pytest.raises(ValueError, match="non-negative"):
        validate_photon_options({"target_policy": {"min_trade_value": -1}})


def test_raw_target_config_rejects_explicit_ordinary_position_fields() -> None:
    _normalized, notes = validate_portfolio_dict(
        {
            "name": "invalid",
            "strategies": [
                {
                    "name": "allocator",
                    "position_mode": "target",
                    "quantity_expr": "0.25",
                    "qty_type": "weight",
                    "entry_time": "next_open",
                    "exit_time": "next_open",
                    "side": "long",
                    "max_positions": 5,
                }
            ],
        },
        strict=True,
    )

    errors = [note for note in notes if note.level == "error"]
    assert any(note.path.endswith(".side") for note in errors)
    assert any(note.path.endswith(".max_positions") for note in errors)


@pytest.mark.parametrize("field", ["setup_skip", "entry_skip"])
def test_target_strategy_refuses_setup_and_entry_skip(field):
    """Target decisions have no setup or entry step: a skip formula would be ignored."""
    import numpy as np
    import pandas as pd

    from photontest import AdvancedStrategy
    from photontest.engine.run import run_backtest

    dates = pd.bdate_range("2024-01-02", periods=6)
    frame = pd.DataFrame(
        {"O": 10.0, "H": 12.0, "L": 8.0, "C": 11.0, "V": 1e6},
        index=pd.MultiIndex.from_product([dates, ["A"]], names=["date", "symbol"]),
    )
    strategy = AdvancedStrategy(
        name="t", position_mode="target", side="long", entry_setup="", exit_rule="",
        quantity_expr="10", qty_type="shares", entry_time="next_open", exit_time="next_open",
        **{field: "1"},
    )
    with pytest.raises(ValueError, match=f"does not support {field}"):
        run_backtest([strategy], frame, 100_000.0, {"liquidate_on_end": True})


def _target_run_data():
    import pandas as pd
    from photontest.data import prepare_multiindex_data

    frames = []
    for symbol, base in (("AAA", 100.0), ("BBB", 50.0)):
        closes = [base + 0.5 + step for step in range(6)]
        frames.append(pd.DataFrame({
            "date": pd.bdate_range("2024-01-01", periods=6),
            "O": [c - 0.5 for c in closes], "H": [c + 0.5 for c in closes],
            "L": [c - 1.5 for c in closes], "C": closes, "V": [1e6] * 6, "symbol": symbol,
        }).set_index("date"))
    data = prepare_multiindex_data(frames)
    data.attrs["instrument_metadata_by_symbol"] = {
        s: {"price_currency": "USD", "point_value": 1} for s in ("AAA", "BBB")
    }
    return data


def _target_strategy(name: str, symbol: str) -> StrategyConfig:
    return StrategyConfig(
        name=name, position_mode="target", side="long", entry_setup="", exit_rule="",
        qty_type="weight", quantity_expr="0.4", entry_time="next_open", exit_time="next_open",
        symbols=[symbol],
    )


@pytest.mark.parametrize("strategies", [
    [("allocator", "AAA")],
    [("first", "AAA"), ("second", "BBB")],
])
def test_adapter_result_keeps_target_fills_of_a_book_that_never_closes(strategies) -> None:
    # The price rises every day, so a book that holds 40 % sells a few shares each day: those sales are its trades, and
    # its first purchase is a fill that no trade closes. Both must reach the result.
    from photontest.app_services.adapters.photontest_adapter import (
        calculate_metrics_safe,
        convert_to_result_model,
        run_backtest,
    )
    from photontest.app_services.domain.models import RunSpec

    config = PortfolioConfig(
        name="targets", strategies=[_target_strategy(n, s) for n, s in strategies]
    )
    spec = RunSpec("targets", "synthetic", "2024-01-01", "2024-01-08",
                   initial_capital=100_000.0, engine_options={"liquidate_on_end": False})

    results = run_backtest(spec, _target_run_data(), portfolio_config=config)
    metrics = calculate_metrics_safe(results, lambda _event: None, spec.initial_capital)
    model = convert_to_result_model("run", spec, results, metrics, lambda _event: None)

    assert {trade["closed_by"] for trade in model.trades} == {"target change"}
    paid = {"AAA": 101.0, "BBB": 51.0}
    assert all(trade["pnl"] == pytest.approx(trade["shares"] * (trade["exit_price"] - paid[trade["symbol"]]))
               for trade in model.trades)
    assert model.target is not None
    assert model.target["metrics"]["fill_count"] >= len(model.trades) + len(strategies)
    assert {item["strategy_name"] for item in model.target["adjustments"]} == {n for n, _ in strategies}


def test_adapter_result_target_payload_is_strict_json(monkeypatch) -> None:
    # The engine reports an undefined tracking error as NaN; the persisted
    # result must still be strict JSON (the worker writes it with allow_nan=False).
    import json

    import photontest.engine_advanced_fast as engine
    from photontest.app_services.adapters.photontest_adapter import (
        calculate_metrics_safe,
        convert_to_result_model,
        run_backtest,
    )
    from photontest.app_services.domain.models import RunSpec

    def stub(strategies, data, initial_capital, options):
        return {
            "equity_curve": [initial_capital] * 6,
            "final_equity": float(initial_capital),
            "trades": [],
            "position_history": [1] * 6,
            "target": {
                "metrics": {"fill_count": 1, "tracking_error_weight": float("nan")},
                "fills": [{"symbol": "AAA", "quantity": 10.0, "price": float("inf")}],
            },
        }

    monkeypatch.setattr(engine, "run_backtest_advanced_fast", stub)
    config = PortfolioConfig(name="targets", strategies=[_target_strategy("allocator", "AAA")])
    spec = RunSpec("targets", "synthetic", "2024-01-01", "2024-01-08", initial_capital=100_000.0)

    results = run_backtest(spec, _target_run_data(), portfolio_config=config)
    metrics = calculate_metrics_safe(results, lambda _event: None, spec.initial_capital)
    model = convert_to_result_model("run", spec, results, metrics, lambda _event: None)

    target = json.loads(model.to_json())["target"]
    assert target["metrics"] == {"fill_count": 1, "tracking_error_weight": None}
    assert target["fills"] == [{"symbol": "AAA", "quantity": 10.0, "price": None}]
