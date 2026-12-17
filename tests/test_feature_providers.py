from __future__ import annotations

import numpy as np
import pandas as pd

import photontest as pt
from photontest.engine.run import coerce_to_cache, run_backtest
from photontest.feature_providers import (
    collect_declared_feature_output_names,
    compute_feature_providers,
    feature_provider_contract_entries,
    load_feature_providers,
    max_feature_provider_history_bars,
    normalize_feature_provider_specs,
)


def _make_trending_ohlcv() -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-03-06", periods=6, freq="B")
    rows: list[dict[str, object]] = []
    symbols = {
        "ALPHA": [10.0, 10.5, 11.0, 11.5, 12.0, 12.5],
        "BETA": [20.0, 20.8, 21.6, 22.4, 23.2, 24.0],
    }
    for symbol, closes in symbols.items():
        for index, trade_date in enumerate(dates):
            close = closes[index]
            rows.append(
                {
                    "date": trade_date,
                    "symbol": symbol,
                    "open": close * 0.99,
                    "high": close * 1.01,
                    "low": close * 0.98,
                    "close": close,
                    "volume": 1_000_000 + (index * 10_000),
                }
            )
    return pd.DataFrame(rows).set_index(["date", "symbol"]).sort_index()


def _strategy(entry_setup: str = "quality_signal > 0") -> pt.AdvancedStrategy:
    return pt.AdvancedStrategy(
        name="QualityLong",
        side="long",
        entry_setup=entry_setup,
        exit_rule="bars_held >= 1",
        setup_score="quality_signal",
        max_positions=1,
        qty_type="shares",
        quantity=1,
    )


def test_feature_provider_preflight_collects_outputs_and_history() -> None:
    providers = load_feature_providers(
        normalize_feature_provider_specs(
            {
                "feature_providers": [
                    {
                        "path": "tests.feature_provider_helpers:build_quality_provider",
                        "config": {"history_bars_required": 7},
                    },
                    "tests.feature_provider_helpers:build_quality_twice_provider",
                ]
            }
        ),
        engine_mode="backtest",
    )
    assert collect_declared_feature_output_names(providers) == {
        "quality_gate",
        "quality_gate_twice",
    }
    assert max_feature_provider_history_bars(providers) == 7
    contract_entries = feature_provider_contract_entries(providers)
    assert (
        contract_entries[0]["builder_path"]
        == "tests.feature_provider_helpers:build_quality_provider"
    )
    assert contract_entries[1]["declared_outputs"] == ["quality_gate_twice"]


def test_compute_feature_providers_respects_declaration_order() -> None:
    df = _make_trending_ohlcv()
    cache = coerce_to_cache(df)
    base_mats = {"O": cache.O, "H": cache.H, "L": cache.L, "C": cache.C, "V": cache.V}
    providers = load_feature_providers(
        normalize_feature_provider_specs(
            {
                "feature_providers": [
                    "tests.feature_provider_helpers:build_quality_provider",
                    "tests.feature_provider_helpers:build_quality_twice_provider",
                ]
            }
        ),
        engine_mode="backtest",
    )
    computed, provenance = compute_feature_providers(
        providers,
        cache,
        base_mats,
        engine_mode="backtest",
        options={},
    )
    np.testing.assert_allclose(
        computed["quality_gate_twice"], computed["quality_gate"] * 2.0
    )
    assert (
        provenance[0]["builder_path"]
        == "tests.feature_provider_helpers:build_quality_provider"
    )


def test_run_backtest_accepts_feature_provider_outputs_in_library_context() -> None:
    df = _make_trending_ohlcv()
    result = run_backtest(
        _strategy(),
        df,
        options={
            "feature_providers": [
                {
                    "path": "tests.feature_provider_helpers:build_quality_provider",
                    "config": {"history_bars_required": 3},
                }
            ],
            "library": {"quality_signal": "quality_gate"},
        },
    )
    assert result["trades"]
    assert result["final_equity"] != result["initial_capital"]


def test_run_manifest_binds_materialized_feature_provider_content() -> None:
    df = _make_trending_ohlcv()

    def run(multiplier: float) -> dict:
        return run_backtest(
            _strategy(),
            df,
            options={
                "feature_providers": [
                    {
                        "path": "tests.feature_provider_helpers:build_quality_provider",
                        "config": {"multiplier": multiplier},
                    }
                ],
                "library": {"quality_signal": "quality_gate"},
            },
        )

    assert (
        run(1.0)["input_manifest"]["manifest_sha256"]
        != run(2.0)["input_manifest"]["manifest_sha256"]
    )
