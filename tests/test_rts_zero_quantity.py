"""Imported RealTest zero-weight sizing stays an explicit no-entry control."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from photontest.app_services.adapters.photontest_adapter import (
    build_advanced_strategies_from_config,
    build_protocol_strategies_from_config,
    build_strategies_from_config,
    run_backtest as run_managed_backtest,
    validate_portfolio_config,
)
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.config_schema import ConfigError, PORTFOLIO_SCHEMA_VERSION
from photontest.engine.python_portfolio import run_backtest_protocol
from photontest.loader import load, save
from photontest.realtest_execution import _run_photon, _strategy_from_dict
from photontest.rts_import import import_rts


def _source(weight: str = "0") -> str:
    return f"""
Parameters:
    weight: {weight}

Strategy: Disabled
    EntrySetup: 1
    ExitRule: 0
    EntryTime: ThisClose
    MaxPositions: 1
    QtyType: Percent
    Quantity: weight

Strategy: Control
    EntrySetup: 1
    ExitRule: 0
    EntryTime: ThisClose
    MaxPositions: 1
    QtyType: Shares
    Quantity: 1
"""


def _probe_data() -> pd.DataFrame:
    index = pd.MultiIndex.from_product(
        [pd.to_datetime(["2025-01-06", "2025-01-07"]), ["AAA"]],
        names=["date", "symbol"],
    )
    data = pd.DataFrame(
        {"O": 100.0, "H": 100.0, "L": 100.0, "C": 100.0, "V": 1_000_000.0},
        index=index,
    )
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1.0},
    }
    return data


def _protocol_probe_data() -> pd.DataFrame:
    dates = pd.date_range("2025-01-01", periods=30, freq="D")
    index = pd.MultiIndex.from_product([dates, ["AAA"]], names=["date", "symbol"])
    close = pd.Series(range(100, 130), index=index, dtype=float)
    data = pd.DataFrame(
        {
            "O": close,
            "H": close + 1.0,
            "L": close - 1.0,
            "C": close,
            "V": 1_000_000.0,
        },
        index=index,
    )
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1.0},
    }
    return data


def _imported_config(tmp_path: Path) -> PortfolioConfig:
    source = tmp_path / "zero_weight.rts"
    source.write_text(_source(), encoding="utf-8")
    raw, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]
    assert len(raw["strategies"]) == 2
    assert raw["strategies"][0]["quantity"] == 0.0
    assert raw["strategies"][1]["quantity"] == 1.0
    return load(source)


def test_imported_zero_quantity_load_and_json_roundtrip(tmp_path: Path) -> None:
    config = _imported_config(tmp_path)

    assert validate_portfolio_config(config)["valid"]
    built = build_advanced_strategies_from_config(config)[0]
    assert built.quantity == 1.0
    assert built.quantity_expr == "0"
    assert config.strategies[0].quantity == 0.0
    live = validate_portfolio_config(config, live_safe=True)
    assert not live["valid"]
    assert any("quantity must be > 0" in error for error in live["errors"])

    saved = tmp_path / "zero_weight.json"
    save(config, saved)
    saved_payload = json.loads(saved.read_text(encoding="utf-8"))
    assert saved_payload["strategies"][0]["quantity"] == 0.0
    reloaded = load(saved)
    assert [strategy.name for strategy in reloaded.strategies] == [
        "Disabled",
        "Control",
    ]
    assert reloaded.strategies[0].quantity == 0.0
    assert validate_portfolio_config(reloaded)["valid"]


def test_imported_zero_quantity_skips_entry_but_control_trades(tmp_path: Path) -> None:
    config = _imported_config(tmp_path)
    spec, warnings, errors = build_run_spec_from_portfolio(
        config,
        extra_options={
            "slippage_bps": 0.0,
            "liquidate_on_end": True,
            "time_index_guard": "off",
        },
        start_date_override="2025-01-06",
        end_date_override="2025-01-07",
        initial_capital_override=10_000.0,
        data_source_override="synthetic",
    )
    assert not warnings
    assert not errors
    result = run_managed_backtest(
        spec,
        _probe_data(),
        portfolio_config=config,
    )

    assert result["account_summary"]["closure_status"] == "closed"
    assert result["trades"]
    assert all(trade["strategy"] != "Disabled" for trade in result["trades"])
    assert any(trade["strategy"] == "Control" for trade in result["trades"])


def test_imported_zero_with_nonfinite_expression_does_not_use_placeholder_size(
    tmp_path: Path,
) -> None:
    config = _imported_config(tmp_path)
    config.strategies[0].quantity_expr = "nan"
    spec, _warnings, errors = build_run_spec_from_portfolio(
        config,
        extra_options={
            "slippage_bps": 0.0,
            "liquidate_on_end": True,
            "time_index_guard": "off",
        },
        start_date_override="2025-01-06",
        end_date_override="2025-01-07",
        initial_capital_override=10_000.0,
        data_source_override="synthetic",
    )
    assert not errors

    result = run_managed_backtest(spec, _probe_data(), portfolio_config=config)

    assert all(trade["strategy"] != "Disabled" for trade in result["trades"])
    assert any(trade["strategy"] == "Control" for trade in result["trades"])


def test_negative_imported_quantity_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "negative_weight.rts"
    source.write_text(_source("-1"), encoding="utf-8")
    with pytest.raises(ConfigError, match="quantity"):
        load(source)


def test_ordinary_zero_quantity_without_import_provenance_is_rejected(
    tmp_path: Path,
) -> None:
    raw = {
        "schema_version": PORTFOLIO_SCHEMA_VERSION,
        "name": "ordinary-zero",
        "strategies": [
            {
                "name": "S",
                "entry_setup": "1",
                "exit_rule": "0",
                "qty_type": "percent",
                "quantity": 0.0,
            }
        ],
    }
    path = tmp_path / "ordinary_zero.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="quantity"):
        load(path)
    config = PortfolioConfig.from_dict(raw)
    assert not validate_portfolio_config(config)["valid"]


@pytest.mark.parametrize("qty_type", ["percent", "fraction", "money", "shares"])
def test_direct_constructor_rejects_zero_order_size(qty_type: str) -> None:
    from photontest import AdvancedStrategy

    with pytest.raises(ValueError, match="quantity"):
        AdvancedStrategy(
            name="disabled",
            side="long",
            qty_type=qty_type,
            quantity=0.0,
            entry_setup="1",
            exit_rule="0",
        )


def test_imported_zero_quantity_preserves_authored_expression(tmp_path: Path) -> None:
    config = _imported_config(tmp_path)
    config.strategies[0].quantity_expr = "0 if C > 0 else 1"

    built = build_advanced_strategies_from_config(config)[0]

    assert built.quantity == 1.0
    assert built.quantity_expr == "0 if C > 0 else 1"
    assert config.strategies[0].quantity == 0.0


def test_general_strategy_builder_preserves_imported_zero_lowering(tmp_path: Path) -> None:
    config = _imported_config(tmp_path)

    built = build_strategies_from_config(config)[0]

    assert built.quantity == 1.0
    assert built.quantity_expr == "0"


def test_managed_mixed_protocol_keeps_imported_zero_disabled_and_python_sibling(
) -> None:
    config = PortfolioConfig(
        name="mixed-protocol-zero",
        strategies=[
            StrategyConfig(
                name="Disabled",
                entry_setup="1",
                exit_rule="0",
                quantity=0.0,
                max_positions=1,
            ),
            StrategyConfig(
                name="PythonControl",
                strategy_type="python",
                python_strategy_id="photontest.example.moving_average",
                python_parameters={"lookback": 2},
                quantity=0.25,
                max_positions=1,
            ),
        ],
        realtest_source={"strategies": [{"name": "Disabled"}]},
    )
    assert validate_portfolio_config(config)["valid"]
    spec = RunSpec(
        config.name,
        "synthetic",
        "2025-01-01",
        "2025-01-30",
        initial_capital=10_000.0,
        engine_options={
            "engine": "photon",
            "use_portfolio_config": True,
            "liquidate_on_end": True,
            "fee_bps": 0.0,
            "slippage_bps": 0.0,
            "time_index_guard": "off",
        },
    )

    strategies = build_protocol_strategies_from_config(config)
    assert strategies[0].name == "Disabled"
    assert strategies[0].quantity == 1.0
    assert strategies[0]._strat.quantity_expr == "0"
    assert strategies[1].name == "PythonControl"
    assert strategies[1].quantity == 0.25

    data = _protocol_probe_data()
    disabled_result = run_backtest_protocol(
        strategies[0],
        data,
        initial_capital=10_000.0,
        options={"liquidate_on_end": True},
    )
    python_result = run_backtest_protocol(
        strategies[1],
        data,
        initial_capital=10_000.0,
        options={
            "liquidate_on_end": True,
            "python_worker_boundary": "diagnostic_in_process",
            "market": "equity",
            "account_model": "usd_cash_equities",
            "instrument_metadata_by_symbol": data.attrs[
                "instrument_metadata_by_symbol"
            ],
        },
    )

    assert not disabled_result["trades"]
    assert python_result["trades"]

    with pytest.raises(ValueError, match="Mixed DSL and Python portfolios are unavailable"):
        run_managed_backtest(spec, data, portfolio_config=config)


def test_import_provenance_does_not_admit_python_zero_quantity() -> None:
    config = PortfolioConfig(
        name="python-zero",
        strategies=[
            StrategyConfig(
                name="PythonZero",
                strategy_type="python",
                python_strategy_id="photontest.example.moving_average",
                quantity=0.0,
            )
        ],
        realtest_source={"strategies": [{"name": "PythonZero"}]},
    )

    validation = validate_portfolio_config(config)

    assert not validation["valid"]
    assert any("quantity must be > 0" in error for error in validation["errors"])


def test_positive_quantity_with_authored_expression_is_unchanged(tmp_path: Path) -> None:
    config = _imported_config(tmp_path)
    config.strategies[1].qty_type = "percent"
    config.strategies[1].quantity = 0.25
    config.strategies[1].quantity_expr = "2 if C > 0 else 1"

    built = build_advanced_strategies_from_config(config)[1]

    assert built.quantity == 0.25
    assert built.quantity_expr == "2 if C > 0 else 1"


@pytest.mark.parametrize(
    ("quantity_expr", "expected_expr"),
    [(None, "0"), ("0 if C > 0 else 1", "0 if C > 0 else 1")],
)
def test_realtest_execution_lowers_zero_quantity_without_overwriting_expression(
    quantity_expr: str | None,
    expected_expr: str,
) -> None:
    payload = {
        "name": "disabled",
        "side": "long",
        "entry_setup": "1",
        "exit_rule": "0",
        "qty_type": "percent",
        "quantity": 0.0,
    }
    if quantity_expr is not None:
        payload["quantity_expr"] = quantity_expr

    built = _strategy_from_dict(payload, parameters={})

    assert built.quantity == 1.0
    assert built.quantity_expr == expected_expr


def test_realtest_execution_run_keeps_zero_strategy_disabled(tmp_path: Path) -> None:
    source = tmp_path / "zero_weight.rts"
    source.write_text(_source(), encoding="utf-8")
    imported, notes = import_rts(source)
    assert not [note for note in notes if note.level == "error"]

    results = _run_photon(
        imported,
        {
            "initial_capital": 10_000.0,
            "engine_options": {
                "fee_bps": 0.0,
                "slippage_bps": 0.0,
                "liquidate_on_end": True,
                "time_index_guard": "off",
            },
        },
        _probe_data(),
    )
    by_name = {result["strategy_name"]: result for result in results}

    assert not by_name["Disabled"]["trades"]
    assert by_name["Control"]["trades"]


def test_realtest_execution_does_not_lower_target_zero_quantity() -> None:
    with pytest.raises(ValueError, match="quantity"):
        _strategy_from_dict(
            {
                "name": "target",
                "side": "long",
                "position_mode": "target",
                "qty_type": "weight",
                "quantity": 0.0,
                "quantity_expr": "0",
            },
            parameters={},
        )


def test_zero_order_size_does_not_relax_target_constructor_bound() -> None:
    from photontest import AdvancedStrategy

    with pytest.raises(ValueError, match="quantity"):
        AdvancedStrategy(
            name="target", side="long", position_mode="target", qty_type="weight",
            quantity=0.0, quantity_expr="0", entry_setup="1", exit_rule="0",
        )
