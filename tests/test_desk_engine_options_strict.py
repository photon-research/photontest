"""PhotonDesk emits only options the engine reads, so strict_exceptions=True runs.

The Desk schema used to fill in dtype, use_arrays_single/multi and max_same_symbol_side_aware;
the Photon engine reads none of them, so a strict Desk run refused every portfolio. Saved
portfolios and runs that carry them, or an option removed in 0.10.0, still load: a value equal
to the remaining behaviour is dropped, any other value is a migration error.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from photontest.app_services.adapters import photontest_adapter as adapter
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.engine_options_schema import sanitize_engine_options
from photontest.app_services.services.run_manager import _rerunnable_engine_options
from photontest.app_services.services.run_resolution import resolve_run_identity
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.data import prepare_multiindex_data

_OLD_DESK_DEFAULTS = {
    "dtype": "float32",
    "use_arrays_single": False,
    "use_arrays_multi": False,
    "max_same_symbol_side_aware": False,
}


def _portfolio(**engine_options) -> PortfolioConfig:
    return PortfolioConfig(
        name="Strict Desk",
        data_source="demo_etf",
        start_date="2024-01-01",
        end_date="2024-03-29",
        strategies=[StrategyConfig(name="S", entry_setup="C > O", exit_rule="C < O", max_positions=1)],
        engine_options=engine_options,
    )


def _data() -> pd.DataFrame:
    dates = pd.bdate_range("2024-01-01", periods=60)
    close = 100 + np.cumsum(np.sin(np.arange(60)))
    frame = pd.DataFrame(
        {"date": dates, "O": close, "H": close + 1, "L": close - 1, "C": close + 0.5,
         "V": 1000, "symbol": "AAA"}
    ).set_index("date")
    data = prepare_multiindex_data([frame])
    data.attrs["instrument_metadata_by_symbol"] = {"AAA": {"price_currency": "USD", "point_value": 1}}
    return data


def test_desk_defaults_emit_no_option_the_engine_does_not_read() -> None:
    clean, _warnings, errors = sanitize_engine_options({}, fill_defaults=True)
    assert errors == []
    assert not set(_OLD_DESK_DEFAULTS) & set(clean)


@pytest.mark.parametrize("stored", [{}, _OLD_DESK_DEFAULTS, {"working_orders_mode": "creation_time"}])
def test_strict_desk_run_succeeds(monkeypatch, stored) -> None:
    # A new portfolio, and a saved one carrying the old Desk defaults or a removed option at
    # its remaining value, both run under strict_exceptions.
    spec, _warnings, errors = build_run_spec_from_portfolio(
        _portfolio(**stored), run_overrides={"strict_exceptions": True}
    )
    assert errors == []
    assert spec.engine_options["strict_exceptions"] is True
    monkeypatch.setattr(adapter, "load_data", lambda *_args, **_kwargs: _data())
    result = adapter.run_full_backtest("strict-desk", spec)
    combined = next(iter(result.equity_curves.values()))
    assert result.entry_signal_matches and combined[-1] != combined[0]  # it traded


@pytest.mark.parametrize(
    "key, value",
    [("working_orders_mode", "fill_time"), ("max_same_symbol_side_aware", True),
     ("capacity_rejected_price_orders_carry", True)],
)
def test_removed_option_at_another_value_is_a_migration_error(key, value) -> None:
    _clean, _warnings, errors = sanitize_engine_options({key: value}, fill_defaults=False)
    assert errors and "was removed" in errors[0] and key in errors[0]
    with pytest.raises(ValueError, match="was removed"):
        _rerunnable_engine_options(RunSpec("P", "data", "2024-01-01", "2024-02-01",
                                           engine_options={key: value}))


def test_saved_run_drops_options_at_the_remaining_behaviour() -> None:
    saved = {
        **_OLD_DESK_DEFAULTS,
        "use_arrays_multi": True,  # speed switch: every value is dropped
        "parallel_backend": "threads",
        "working_orders_mode": "creation_time",
        "derived_prior_provenance_path": None,
        "strict_exceptions": True,
    }
    spec = RunSpec("P", "data", "2024-01-01", "2024-02-01", engine_options=saved)
    assert _rerunnable_engine_options(spec) == {"strict_exceptions": True}
    explicit = _rerunnable_engine_options(
        RunSpec("P", "data", "2024-01-01", "2024-02-01", engine_options={"dtype": "float64"})
    )
    assert explicit == {"dtype": "float64"}  # read by Python-strategy runs


def test_run_identity_is_unchanged_by_the_dropped_defaults() -> None:
    config = _portfolio(instrument_metadata_by_symbol={"AAA": {"price_currency": "USD", "point_value": 1}})
    old = RunSpec("P", "data", "2024-01-01", "2024-02-01", engine_options=dict(_OLD_DESK_DEFAULTS))
    new = RunSpec("P", "data", "2024-01-01", "2024-02-01", engine_options={})
    assert (
        resolve_run_identity(old, explicit=config).run_hash
        == resolve_run_identity(new, explicit=config).run_hash
    )
