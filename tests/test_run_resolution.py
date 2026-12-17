from __future__ import annotations

import json

import pytest

from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_resolution import (
    RunResolutionError,
    resolve_run_identity,
    resolve_run_portfolio,
)


def _spec(**options) -> RunSpec:
    return RunSpec("Requested", "data", "2024-01-01", "2024-02-01", engine_options=options)


def _config(name: str = "Requested") -> PortfolioConfig:
    return PortfolioConfig(
        name=name,
        strategies=[StrategyConfig(name="one")],
        engine_options={
            "instrument_metadata_by_symbol": {
                "SPY": {"price_currency": "USD", "point_value": 1}
            }
        },
    )


def test_explicit_portfolio_has_stable_execution_hash_and_source() -> None:
    first = _config()
    second = PortfolioConfig.from_dict(first.to_dict())
    second.created_at = "different"
    second.updated_at = "different"
    left = resolve_run_portfolio(_spec(), explicit=first)
    right = resolve_run_portfolio(_spec(), explicit=second)
    assert left.source == "explicit"
    assert left.config_hash == right.config_hash
    assert json.loads(left.canonical_json)["name"] == "Requested"


@pytest.mark.parametrize("raw", ["{", "[]", "null", "42"])
def test_invalid_inline_snapshot_fails_without_fallback(raw: str) -> None:
    with pytest.raises(RunResolutionError, match="Invalid inline"):
        resolve_run_portfolio(_spec(portfolio_config_json=raw, demo_portfolio=True))


def test_empty_and_duplicate_strategies_fail() -> None:
    with pytest.raises(RunResolutionError, match="at least one"):
        resolve_run_portfolio(_spec(), explicit=PortfolioConfig(name="P"))
    duplicate = PortfolioConfig(
        name="P", strategies=[StrategyConfig(name="same"), StrategyConfig(name="same")]
    )
    with pytest.raises(RunResolutionError, match="unique"):
        resolve_run_portfolio(_spec(), explicit=duplicate)


def test_unknown_python_strategy_fails() -> None:
    config = PortfolioConfig(
        name="P",
        strategies=[
            StrategyConfig(
                name="python",
                strategy_type="python",
                python_strategy_id="does.not.exist",
            )
        ],
    )
    with pytest.raises(RunResolutionError, match="not registered"):
        resolve_run_portfolio(_spec(), explicit=config)


def test_account_capability_preflight_rejects_declared_spot_short() -> None:
    config = PortfolioConfig(
        name="spot-short",
        account_model="usdt_crypto_spot",
        strategies=[StrategyConfig(name="short", side="short")],
        engine_options={
            "asset_class": "crypto_spot",
            "instrument_metadata_by_symbol": {
                "BTCUSDT": {"price_currency": "USDT", "point_value": 1}
            },
        },
    )

    with pytest.raises(RunResolutionError, match="does not support short exposure"):
        resolve_run_portfolio(_spec(), explicit=config)


def test_account_capability_preflight_rejects_unsupported_leverage() -> None:
    config = _config()
    config.engine_options.update({"enable_leverage": True, "max_leverage": 2.0})

    with pytest.raises(RunResolutionError, match="does not support leverage"):
        resolve_run_portfolio(_spec(), explicit=config)


def test_artifact_snapshot_is_root_bound_and_missing_is_blocking(tmp_path) -> None:
    with pytest.raises(RunResolutionError, match="escapes"):
        resolve_run_portfolio(
            _spec(portfolio_config_path="../outside.json"), artifact_root=tmp_path
        )
    with pytest.raises(RunResolutionError, match="does not exist"):
        resolve_run_portfolio(
            _spec(portfolio_config_path="missing.json", demo_portfolio=True),
            artifact_root=tmp_path,
        )


def test_explicit_demo_is_required_and_identified() -> None:
    with pytest.raises(RunResolutionError, match="No portfolio source"):
        resolve_run_portfolio(_spec())
    resolved = resolve_run_portfolio(_spec(demo_portfolio=True))
    assert resolved.source == "explicit_demo"
    assert resolved.config.strategies


def test_managed_run_resolution_failure_precedes_data_and_engine(monkeypatch) -> None:
    from photontest.app_services.adapters import photontest_adapter as adapter

    calls: list[str] = []
    monkeypatch.setattr(adapter, "load_data", lambda *_args, **_kwargs: calls.append("data"))
    monkeypatch.setattr(adapter, "run_backtest", lambda *_args, **_kwargs: calls.append("engine"))
    spec = _spec(use_portfolio_config=True, portfolio_config_json="{")
    with pytest.raises(RunResolutionError, match="Invalid inline"):
        adapter.run_full_backtest("run", spec)
    assert calls == []


def test_low_level_adapter_does_not_infer_demo_from_name() -> None:
    import pandas as pd
    from photontest.app_services.adapters import photontest_adapter as adapter

    with pytest.raises(RunResolutionError, match="resolved PortfolioConfig"):
        adapter.run_backtest(_spec(), pd.DataFrame())


def test_run_identity_ignores_mapping_order_and_runtime_controls() -> None:
    config = _config()
    left = resolve_run_identity(
        _spec(engine="photon", max_workers=1, phase_timing_bar_interval=25,
              simulation_subphase_timing=True, bar_core="auto"),
        explicit=config,
    )
    right = resolve_run_identity(
        _spec(max_workers=8, engine="photon", phase_timing_bar_interval=1000),
        explicit=PortfolioConfig.from_dict(config.to_dict()),
    )

    assert left.run_hash == right.run_hash


def test_run_identity_without_removed_option_matches_base_declared_hash() -> None:
    """The default-off RealTest cost semantic is included in the current identity.

    Wave D1 added the default-off engine option rt_default_tick to the schema (was 3f88919b...).
    2026-11-16: the legacy helper options left the schema (was 611177a5...).
    2026-11-18: L4.3 (5b7bb16b1) StrategyConfig.to_dict omits an unset bar_size (was c1e12cfa...).
    2026-11-23: e3479587e made include_funding_rates default to None (was cac21f2a...).
    """
    assert resolve_run_identity(_spec(), explicit=_config()).run_hash == (
        "7c89e53bcfde668cf9ea8ea929418b7d6f4c334bd20bc3f74583858e128af14c"
    )


@pytest.mark.parametrize(("field", "value"), [
    ("open_slip", "0.01"),
    ("close_slip", "0.01"),
    ("limit_slip", "0.01"),
    ("stop_slip", "0.01"),
    ("ignore_dividends", True),
    ("owner_fees_in_out", [{"date": "2024-01-02", "amount": 10.0}]),
])
def test_run_identity_changes_with_explicit_realtest_semantic_fields(field, value) -> None:
    baseline = _config()
    changed = PortfolioConfig.from_dict(baseline.to_dict())
    setattr(changed.strategies[0], field, value)

    assert resolve_run_identity(_spec(), explicit=baseline).run_hash != resolve_run_identity(
        _spec(), explicit=changed
    ).run_hash


def test_removed_parallel_backend_is_ignored_without_changing_saved_identity() -> None:
    implicit = resolve_run_identity(_spec(), explicit=_config())
    explicit = resolve_run_identity(_spec(parallel_backend="processes"), explicit=_config())
    assert implicit.run_hash == explicit.run_hash


def test_run_identity_normalizes_explicit_engine_defaults() -> None:
    implicit = resolve_run_identity(_spec(), explicit=_config())
    explicit = resolve_run_identity(
        _spec(engine="photon", allocator_mode="fast", shared_cash=True),
        explicit=_config(),
    )

    assert implicit.run_hash == explicit.run_hash


def test_run_identity_changes_with_strategy_semantics_and_data() -> None:
    baseline = _config()
    changed = _config()
    changed.strategies[0].entry_setup = "C > 100"
    base_identity = resolve_run_identity(_spec(), explicit=baseline)
    changed_identity = resolve_run_identity(_spec(), explicit=changed)
    first_data = resolve_run_identity(
        _spec(), explicit=baseline, data_manifest={"content_sha256": "a", "rows": 10}
    )
    second_data = resolve_run_identity(
        _spec(), explicit=baseline, data_manifest={"rows": 10, "content_sha256": "b"}
    )

    assert base_identity.run_hash != changed_identity.run_hash
    assert first_data.run_hash != second_data.run_hash
    assert first_data.data_bound is True


def test_run_identity_ignores_bar_core_in_the_portfolio_config() -> None:
    """The compiled core returns the loop's result, so selecting it in the config's own
    engine options keeps the identity (found when a core session's result differed from
    the loop's only in its identity hashes)."""
    config = _config()
    selected = PortfolioConfig.from_dict({**config.to_dict(), "engine_options": {
        **dict(config.to_dict().get("engine_options") or {}), "bar_core": "auto"}})
    assert (resolve_run_identity(_spec(), explicit=selected).run_hash
            == resolve_run_identity(_spec(), explicit=config).run_hash)


def test_run_identity_ignores_the_setup_settings_and_keeps_its_former_form() -> None:
    """Setup on many cores never changes results: the setup settings leave the identity
    alone, which still carries the parallel_indicators value it always carried (False)."""
    config = _config()
    plain = resolve_run_identity(_spec(), explicit=config)
    for options in ({"parallel_indicators": False}, {"parallel_indicators": True, "max_workers": 3},
                    {"setup_memory_fraction": 0.2}):
        assert resolve_run_identity(_spec(**options), explicit=config).run_hash == plain.run_hash
    canonical = json.loads(plain.canonical_json)
    text = json.dumps(canonical)
    assert '"parallel_indicators": false' in text and '"parallel_backend": "threads"' in text
    assert "setup_memory_fraction" not in text


@pytest.mark.parametrize("options", [
    {"include_pnl_attribution": True},
    {"include_refused_entries": True},
    {"include_pnl_attribution": False, "include_refused_entries": False},
    {"parallel_indicators": False},
    {"parallel_indicators": True, "max_workers": 4, "setup_memory_fraction": 1},
    {"max_workers": 1, "setup_memory_fraction": 0.25},
    {"phase_timing_path": "profile.json", "phase_timing_bar_interval": 25,
     "simulation_subphase_timing": True, "bar_core": "auto",
     "allocator_trace_path": "trace.json", "include_allocator_debug": True,
     "trace_strategies": ["one"]},
])
def test_run_identity_ignores_setup_controls_in_both_portfolio_and_spec(options):
    baseline = _config()
    selected = PortfolioConfig.from_dict(baseline.to_dict())
    selected.engine_options.update(options)
    plain = resolve_run_identity(_spec(), explicit=baseline)
    for spec in (_spec(), _spec(**options), _spec(portfolio_config_json=selected.to_json())):
        resolved = resolve_run_identity(spec, explicit=None if "portfolio_config_json" in spec.engine_options else selected)
        assert resolved.run_hash == plain.run_hash
        assert resolved.portfolio.config_hash == plain.portfolio.config_hash
        canonical = json.loads(resolved.canonical_json)
        assert canonical["run"]["engine_options"]["parallel_indicators"] is False
        assert canonical["run"]["engine_options"]["parallel_backend"] == "threads"
        assert canonical["portfolio"]["engine_options"] == baseline.engine_options
    assert selected.engine_options == {**baseline.engine_options, **options}
