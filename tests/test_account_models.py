from __future__ import annotations

import pytest

from photontest.account_models import (
    AccountCapabilityRequest,
    AccountModelError,
    account_model_registry,
    resolve_account_capabilities,
    validate_account_model,
)


def test_named_account_models_are_executable_and_explicit_about_exclusions() -> None:
    registry = account_model_registry()
    assert registry["schema"] == "photontest.account-model-registry.v1"
    assert {row["model_id"] for row in registry["models"]} == {
        "usd_cash_equities",
        "usd_margin_equities",
        "usd_futures_margin",
        "usdt_crypto_spot",
        "usdt_crypto_linear_perp",
    }
    assert all(row["exclusions"] for row in registry["models"])


def test_account_model_rejects_asset_currency_and_multiplier_mismatch() -> None:
    with pytest.raises(AccountModelError, match="does not support"):
        validate_account_model("usd_cash_equities", asset_class="futures")
    with pytest.raises(AccountModelError, match="settles in EUR"):
        validate_account_model(
            "usd_futures_margin",
            asset_class="futures",
            instrument_metadata={"ES": {"currency": "EUR", "multiplier": 50}},
        )

    with pytest.raises(AccountModelError, match="metadata for realized symbol"):
        validate_account_model(
            "usd_futures_margin",
            asset_class="futures",
            instrument_metadata={},
            required_symbols=("ES",),
        )
    with pytest.raises(AccountModelError, match="finite positive point value"):
        validate_account_model(
            "usdt_crypto_spot",
            asset_class="crypto_spot",
            instrument_metadata={
                "BTCUSDT": {"price_currency": "USDT", "point_value": -1}
            },
        )


def test_direct_protocol_requires_explicit_complete_account_metadata() -> None:
    import numpy as np
    import pandas as pd

    from photontest.engine.python_portfolio import run_backtest_protocol
    from photontest.python_strategy import PythonStrategy

    class NoEntry(PythonStrategy):
        strategy_id = "tests.account-model-no-entry"

        def compile_entries(self, cache):
            return np.zeros_like(cache.C, dtype=bool)

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return False

    dates = pd.date_range("2024-01-01", periods=3, freq="B")
    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": "ES",
            "O": 100.0,
            "H": 101.0,
            "L": 99.0,
            "C": 100.0,
            "V": 1_000.0,
        }
    ).set_index(["date", "symbol"])
    data.attrs["python_worker_boundary"] = "diagnostic_in_process"

    with pytest.raises(AccountModelError, match="explicit account_model"):
        run_backtest_protocol(NoEntry(), data)
    with pytest.raises(AccountModelError, match="point value"):
        run_backtest_protocol(
            NoEntry(),
            data,
            options={
                "market": "futures",
                "account_model": "usd_futures_margin",
                "instrument_metadata_by_symbol": {
                    "ES": {"price_currency": "USD"}
                },
            },
        )

    result = run_backtest_protocol(
        NoEntry(),
        data,
        options={
            "market": "futures",
            "account_model": "usd_futures_margin",
            "point_value": 50.0,
            "instrument_metadata_by_symbol": {
                "ES": {"price_currency": "USD", "point_value": 50}
            },
        },
    )
    assert result["input_manifest"]["account_model"] == "usd_futures_margin"
    assert result["input_manifest"]["instrument_metadata_identity"]


def test_live_margin_model_requires_identified_finite_snapshot() -> None:
    with pytest.raises(AccountModelError, match="margin snapshot"):
        validate_account_model(
            "usd_futures_margin", asset_class="futures", live=True
        )
    model = validate_account_model(
        "usd_futures_margin",
        asset_class="futures",
        live=True,
        margin_snapshot={"identity": "ibkr:acct:2026-07-22", "available": 25_000},
    )
    assert model.model_id == "usd_futures_margin"


def test_account_capability_policy_rejects_unsupported_declared_exposure() -> None:
    metadata = {"BTCUSDT": {"price_currency": "USDT", "point_value": 1}}

    with pytest.raises(AccountModelError, match="does not support short exposure"):
        resolve_account_capabilities(
            AccountCapabilityRequest(
                model_id="usdt_crypto_spot",
                asset_class="crypto_spot",
                instrument_metadata=metadata,
                required_symbols=("BTCUSDT",),
                declared_sides=("short",),
            )
        )

    with pytest.raises(AccountModelError, match="does not support leverage"):
        resolve_account_capabilities(
            AccountCapabilityRequest(
                model_id="usdt_crypto_spot",
                asset_class="crypto_spot",
                instrument_metadata=metadata,
                required_symbols=("BTCUSDT",),
                declared_sides=("long",),
                requested_leverage=2.0,
            )
        )


def test_supported_short_and_leverage_models_remain_available() -> None:
    equity = resolve_account_capabilities(
        AccountCapabilityRequest(
            model_id="usd_cash_equities",
            asset_class="equity",
            instrument_metadata={
                "SPY": {"price_currency": "USD", "point_value": 1}
            },
            required_symbols=("SPY",),
            declared_sides=("short",),
        )
    )
    equity.require_position_change(
        symbol="SPY", current_quantity=0.0, proposed_quantity=-10.0
    )

    perpetual = resolve_account_capabilities(
        AccountCapabilityRequest(
            model_id="usdt_crypto_linear_perp",
            asset_class="crypto_linear_perp",
            instrument_metadata={
                "BTCUSDT": {"price_currency": "USDT", "point_value": 1}
            },
            required_symbols=("BTCUSDT",),
            declared_sides=("long", "short"),
            requested_leverage=3.0,
        )
    )
    perpetual.require_position_change(
        symbol="BTCUSDT", current_quantity=0.0, proposed_quantity=-1.0
    )


def test_resolved_account_policy_guards_mutation_but_allows_safe_reduction() -> None:
    policy = resolve_account_capabilities(
        AccountCapabilityRequest(
            model_id="usdt_crypto_spot",
            asset_class="crypto_spot",
            instrument_metadata={
                "BTCUSDT": {"price_currency": "USDT", "point_value": 1}
            },
            required_symbols=("BTCUSDT",),
            declared_sides=("long",),
        )
    )

    policy.require_position_change(
        symbol="BTCUSDT", current_quantity=0.0, proposed_quantity=1.0
    )
    policy.require_position_change(
        symbol="BTCUSDT", current_quantity=-2.0, proposed_quantity=-1.0
    )
    policy.require_position_change(
        symbol="BTCUSDT", current_quantity=-1.0, proposed_quantity=0.0
    )
    with pytest.raises(AccountModelError, match="does not support short exposure"):
        policy.require_position_change(
            symbol="BTCUSDT", current_quantity=0.0, proposed_quantity=-1.0
        )
    with pytest.raises(AccountModelError, match="does not support short exposure"):
        policy.require_position_change(
            symbol="BTCUSDT", current_quantity=-1.0, proposed_quantity=-2.0
        )
    with pytest.raises(AccountModelError, match="outside the validated symbol set"):
        policy.require_position_change(
            symbol="ETHUSDT", current_quantity=0.0, proposed_quantity=1.0
        )


def test_direct_protocol_rejects_crypto_spot_short_before_execution() -> None:
    import numpy as np
    import pandas as pd

    from photontest.engine.python_portfolio import run_backtest_protocol
    from photontest.python_strategy import PythonStrategy

    class SpotShort(PythonStrategy):
        strategy_id = "tests.account-model-spot-short"
        side = "short"
        max_positions = 1

        def compile_entries(self, cache):
            entries = np.zeros_like(cache.C, dtype=bool)
            entries[1, 0] = True
            return entries

        def evaluate_exit(self, bar, symbol_idx, fill_price, bars_held, arrays):
            return bars_held >= 1

    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": "BTCUSDT",
            "O": 40_000.0,
            "H": 40_500.0,
            "L": 39_500.0,
            "C": 40_100.0,
            "V": 1_000.0,
        }
    ).set_index(["date", "symbol"])
    data.attrs["python_worker_boundary"] = "diagnostic_in_process"

    with pytest.raises(AccountModelError, match="does not support short exposure"):
        run_backtest_protocol(
            SpotShort(),
            data,
            options={
                "market": "crypto_spot",
                "account_model": "usdt_crypto_spot",
                "instrument_metadata_by_symbol": {
                    "BTCUSDT": {"price_currency": "USDT", "point_value": 1}
                },
            },
        )


def test_photon_engine_rejects_spot_short_at_mutation_boundary() -> None:
    import pandas as pd

    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    data = pd.DataFrame(
        {
            "date": dates,
            "symbol": "BTCUSDT",
            "O": 40_000.0,
            "H": 40_500.0,
            "L": 39_500.0,
            "C": 40_100.0,
            "V": 1_000.0,
        }
    ).set_index(["date", "symbol"])
    strategy = AdvancedStrategy(
        name="spot-short",
        side="short",
        entry_setup="1",
        exit_rule="BarsHeld >= 1",
        max_positions=1,
        qty_type="percent",
        quantity=0.1,
    )

    with pytest.raises(AccountModelError, match="does not support short exposure"):
        run_backtest_advanced_fast(
            strategy,
            data,
            options={
                "market": "crypto_spot",
                "account_model": "usdt_crypto_spot",
                "instrument_metadata_by_symbol": {
                    "BTCUSDT": {"price_currency": "USDT", "point_value": 1}
                },
            },
        )
