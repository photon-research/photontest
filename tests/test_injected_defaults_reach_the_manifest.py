"""Exercise injected defaults through the managed builder-to-manifest path.

The review found unit coverage for tracking schema-injected defaults, but no test executed the
adapter path that turns a managed RunSpec into a run input manifest. These tests contrast an
omitted timeframe with the same value explicitly supplied by the caller, proving provenance
depends on declaration rather than value equality.
"""
from __future__ import annotations

import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.data import prepare_multiindex_data


_MANIFEST_BUILT = "manifest built; stop before engine"


def _small_loaded_frame() -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "O": [100.0, 101.0],
            "H": [101.0, 102.0],
            "L": [99.0, 100.0],
            "C": [100.5, 101.5],
            "V": [1000, 1000],
            "symbol": ["AAA", "AAA"],
        }
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["instrument_metadata_by_symbol"] = {
        "AAA": {"price_currency": "USD", "point_value": 1}
    }
    return data


def _manifest_for_user_options(
    monkeypatch, user_options: dict, portfolio_engine_options: dict | None = None
) -> dict:
    portfolio = PortfolioConfig(
        name="Manifest provenance",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-01-02",
        strategies=[
            StrategyConfig(
                name="Always out",
                entry_setup="1",
                exit_rule="0",
                max_positions=1,
            )
        ],
        engine_options=portfolio_engine_options or {},
    )
    spec, _warnings, errors = build_run_spec_from_portfolio(
        portfolio,
        run_overrides=user_options,
    )
    assert errors == []

    monkeypatch.setattr(adapter, "load_data", lambda *_args, **_kwargs: _small_loaded_frame())

    def stop_before_engine(*_args, **_kwargs):
        raise RuntimeError(_MANIFEST_BUILT)

    monkeypatch.setattr(adapter, "run_backtest", stop_before_engine)
    with pytest.raises(RuntimeError, match=_MANIFEST_BUILT):
        adapter.run_full_backtest("manifest-provenance-test", spec)

    return spec.data_provenance["input_manifest"]


def test_injected_timeframe_is_not_explicit_configuration(monkeypatch) -> None:
    manifest = _manifest_for_user_options(monkeypatch, {})

    assert (
        manifest["semantic_field_provenance"]["timeframe"]
        != "explicit_configuration"
    )


def test_unspecified_timezone_and_calendar_stay_unset_in_managed_manifest(monkeypatch) -> None:
    manifest = _manifest_for_user_options(monkeypatch, {})

    assert manifest["timezone"] is None
    assert manifest["calendar"] is None
    assert manifest["data_contract"]["timezone"] is None
    assert manifest["data_contract"]["calendar"] is None
    assert manifest["semantic_field_provenance"]["timezone"] == "unavailable"
    assert manifest["semantic_field_provenance"]["calendar"] == "unavailable"


def test_managed_manifest_records_configured_timezone_and_calendar(monkeypatch) -> None:
    manifest = _manifest_for_user_options(
        monkeypatch, {"timezone": "UTC", "calendar": "24/7"}
    )

    assert manifest["timezone"] == "UTC"
    assert manifest["calendar"] == "24/7"
    assert manifest["semantic_field_provenance"]["timezone"] == "explicit_configuration"
    assert manifest["semantic_field_provenance"]["calendar"] == "explicit_configuration"


def test_managed_manifest_identity_uses_effective_delisting_metadata(monkeypatch) -> None:
    configured = {
        "instrument_metadata_by_symbol": {
            "AAA": {
                "price_currency": "USD",
                "point_value": 1,
                "delist_date": "2024-01-02",
                "delisting_source": "portfolio.csv",
            }
        }
    }
    captured: dict = {}
    original_builder = adapter.build_run_input_manifest

    def capture_builder(**kwargs):
        captured.update(kwargs)
        return original_builder(**kwargs)

    monkeypatch.setattr(adapter, "build_run_input_manifest", capture_builder)
    manifest = _manifest_for_user_options(monkeypatch, {}, configured)

    contract = captured["data_contract"]
    from photontest.account_models import instrument_metadata_identity

    effective = {
        "AAA": {
            "price_currency": "USD",
            "point_value": 1,
            "delist_date": "2024-01-02",
            "delisting_source": "portfolio.csv",
        }
    }
    assert contract["instrument_economics"]["identity_sha256"] == instrument_metadata_identity(effective)
    assert manifest["data_contract"]["instrument_economics"]["identity_sha256"] == instrument_metadata_identity(effective)


def test_caller_declared_default_timeframe_is_explicit_configuration(monkeypatch) -> None:
    manifest = _manifest_for_user_options(monkeypatch, {"timeframe": "1d"})

    assert (
        manifest["semantic_field_provenance"]["timeframe"]
        == "explicit_configuration"
    )
