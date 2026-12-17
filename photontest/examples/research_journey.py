"""Installed offline daily + intraday research journey."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from photontest.advanced_strategy import AdvancedStrategy
from photontest.app_services.adapters.photontest_adapter import (
    calculate_metrics_safe,
    convert_to_result_model,
)
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_resolution import resolve_run_identity
from photontest.app_services.services.result_store import ResultStore
from photontest.data_sources.flexdata_capability import probe_flexdata_capability
from photontest.engine_advanced_fast import run_backtest_advanced_fast
from photontest.result_helpers import summary as render_summary

INSTALLED_EXTRAS = ["data", "research", "gui"]

def demo_data(*, intraday: bool = False) -> pd.DataFrame:
    """Return the deterministic offline data used by the installed journey."""
    if intraday:
        timestamps = [
            session + pd.Timedelta(minutes=9 * 60 + 30 + 5 * bar)
            for session in pd.bdate_range("2024-02-01", periods=4)
            for bar in range(12)
        ]
        index = pd.DatetimeIndex(timestamps)
        close = 50.0 + np.arange(len(index), dtype=float) * 0.03
        volume = 50_000.0
        spread = 0.08
    else:
        index = pd.bdate_range("2024-01-02", periods=32)
        close = 100.0 + np.arange(len(index), dtype=float) * 0.6
        volume = 1_000_000.0
        spread = 0.5
    frame = pd.DataFrame(
        {"O": close - spread / 2, "H": close + spread, "L": close - spread, "C": close, "V": volume},
        index=index,
    )
    frame["symbol"] = "DEMO"
    return frame.set_index("symbol", append=True).rename_axis(["date", "symbol"])


_data = demo_data


def _run_one(
    store: ResultStore, *, name: str, data: pd.DataFrame, timeframe: str
) -> dict:
    intraday = timeframe != "1d"
    strategy = AdvancedStrategy(
        name=name.replace(" ", ""),
        side="long",
        entry_setup="SessionBarNum <= 2 & C > O" if intraday else "C > MA(C, 3)",
        exit_rule="EndOfDay == 1" if intraday else "bars_held >= 3",
        max_positions=1,
        qty_type="percent",
        quantity=0.8,
    )
    initial_capital = 100_000.0
    options = {"engine": "photon", "timeframe": timeframe, "core": "rust"}  # Python only if the Rust core is missing
    if intraday:
        options["bars_per_session"] = 12
    result = run_backtest_advanced_fast(
        strategy, data, initial_capital=initial_capital, options=options
    )
    metrics = calculate_metrics_safe(result, initial_capital=initial_capital)
    spec = RunSpec(
        portfolio_name=name,
        data_source="redistributable:generated-demo",
        start_date=str(data.index.get_level_values(0).min().date()),
        end_date=str(data.index.get_level_values(0).max().date()),
        initial_capital=initial_capital,
        engine_options=options,
        notes="Offline redistributable installed research journey.",
    )
    config = PortfolioConfig(
        name=name,
        strategies=[
            StrategyConfig(
                name=strategy.name,
                side="long",
                entry_setup=strategy.entry_setup,
                exit_rule=strategy.exit_rule,
                max_positions=1,
                qty_type="percent",
                quantity=0.8,
            )
        ],
        initial_capital=initial_capital,
        data_source=spec.data_source,
        start_date=spec.start_date,
        end_date=spec.end_date,
        engine_options=options,
    )
    data_manifest = {
        "provider": "photontest_public_demo",
        "synthetic": True,
        "rows": len(data),
        "content_sha256": hashlib.sha256(
            pd.util.hash_pandas_object(data, index=True).values.tobytes()
        ).hexdigest(),
    }
    declared_identity = resolve_run_identity(spec, explicit=config)
    data_bound_identity = resolve_run_identity(
        spec, explicit=config, data_manifest=data_manifest
    )
    spec.data_provenance = {
        "run_identity": {
            "schema_version": "photontest.run-identity.v1",
            "declared_hash": declared_identity.run_hash,
            "data_bound_hash": data_bound_identity.run_hash,
        }
    }
    record = store.create_run(spec)
    model = convert_to_result_model(record.run_id, spec, result, metrics)
    store.save_result(record.run_id, model)
    reopened = store.load_result(record.run_id)
    if reopened is None or reopened.to_dict() != model.to_dict():
        raise RuntimeError(f"persisted result did not reopen exactly: {name}")
    return {
        "run_id": record.run_id,
        "bar_count": len(data),
        "trade_count": len(model.trades),
        "entry_signal_matches": model.entry_signal_matches,
        "metrics": {
            key: model.portfolio_metrics[key]
            for key in ("TotalReturnPct", "MaxDrawdownPct", "Trades")
            if key in model.portfolio_metrics
        },
        "summary": render_summary(result),
        "reopened_exactly": True,
        "artifact_path": record.artifact_path,
        "run_identity": model.run_identity,
    }


def run_public_research_journey(output_dir: str | Path) -> dict:
    store = ResultStore(data_dir=Path(output_dir))
    flexdata = probe_flexdata_capability()
    return {
        "claim": "offline_redistributable_public_journey",
        "data_classification": "illustrative_synthetic",
        "purpose": "installation_and_persistence_smoke",
        "installed_extras": INSTALLED_EXTRAS,
        "daily": _run_one(store, name="Public daily trend", data=_data(intraday=False), timeframe="1d"),
        "intraday": _run_one(store, name="Public intraday session", data=_data(intraday=True), timeframe="5m"),
        "flexdata": {
            "available": flexdata.available,
            "compatible": flexdata.compatible,
            "diagnostic_code": flexdata.diagnostic_code,
            "diagnostic": f"FlexData: {flexdata.guidance}",
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journey", choices=["research-journey"])
    parser.add_argument("--output", "--output-dir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--json", action="store_true", help="Print the full provenance JSON")
    args = parser.parse_args(argv)
    result = run_public_research_journey(args.output_dir)
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print("Daily demo")
        print(result["daily"]["summary"])
        print("\nIntraday demo")
        print(result["intraday"]["summary"])
        print("\nNext steps:")
        print("  1. Use probe_signals to inspect entry-rule matches.")
        print("  2. Open the saved run in PhotonDesk.")
        print("  3. Continue with docs/agent/COOKBOOK.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
