"""Export a validated PhotonDesk run as a small reproducible Python script."""

from __future__ import annotations

import json
import pprint
import re

from photontest.app_services.domain.models import RunSpec
from photontest.app_services.domain.portfolio_config import PortfolioConfig
from photontest.app_services.services.run_resolution import resolve_run_identity


def suggest_export_filename(name: str | None) -> str:
    """Return a safe Python filename derived from a portfolio name."""
    stem = re.sub(r"[^0-9A-Za-z]+", "_", (name or "").strip()).strip("_")
    if not stem:
        stem = "strategy"
    if stem[0].isdigit():
        stem = f"strategy_{stem}"
    return f"{stem}.py"


def _normalize_config(portfolio_config: dict) -> dict:
    """Validate once and emit the complete current schema, including defaults."""
    raw = dict(portfolio_config or {})
    raw.setdefault("name", "ExportedPortfolio")
    raw.setdefault("strategies", [])
    raw.setdefault("initial_capital", 100000.0)
    raw.setdefault("data_source", "demo_etf")
    raw.setdefault("start_date", "2020-01-01")
    raw.setdefault("end_date", "2024-01-01")
    raw.setdefault("engine_options", {})
    return PortfolioConfig.from_dict(raw).to_dict()


def _run_spec(config: dict) -> RunSpec:
    options = dict(config.get("engine_options") or {})
    options.update(
        {
            "use_portfolio_config": True,
            "portfolio_config_json": json.dumps(
                config, sort_keys=True, separators=(",", ":"), allow_nan=False
            ),
        }
    )
    return RunSpec(
        portfolio_name=str(config["name"]),
        data_source=str(config["data_source"]),
        start_date=str(config["start_date"]),
        end_date=str(config["end_date"]),
        initial_capital=float(config["initial_capital"]),
        engine_options=options,
        data_provenance=dict(config.get("data_provenance") or {}) or None,
    )


def export_portfolio_config_to_python(
    portfolio_config: dict,
    *,
    run_label: str | None = None,
) -> str:
    """Render a standalone script that uses the managed canonical run path."""
    config = _normalize_config(portfolio_config)
    spec = _run_spec(config)
    declared_hash = resolve_run_identity(spec).run_hash
    config_literal = pprint.pformat(config, indent=2, width=88, sort_dicts=True)
    label = f" Exported from {run_label}." if run_label else ""
    module_docstring = repr(
        f"Reproduce {config['name']}.{label}\n\n"
        "The embedded configuration is validated and routed through the same managed\n"
        "run path as PhotonDesk. The declared identity is checked before data loading;\n"
        "the completed result also records a data-bound identity."
    )

    return f'''{module_docstring}
from __future__ import annotations

import json

from photontest.app_services.adapters.photontest_adapter import run_full_backtest
from photontest.app_services.domain.models import RunSpec
from photontest.app_services.services.run_resolution import resolve_run_identity


PORTFOLIO_CONFIG = {config_literal}
EXPECTED_DECLARED_RUN_HASH = {declared_hash!r}


def build_run_spec() -> RunSpec:
    options = dict(PORTFOLIO_CONFIG.get("engine_options") or {{}})
    options.update({{
        "use_portfolio_config": True,
        "portfolio_config_json": json.dumps(
            PORTFOLIO_CONFIG, sort_keys=True, separators=(",", ":"), allow_nan=False
        ),
    }})
    return RunSpec(
        portfolio_name=str(PORTFOLIO_CONFIG["name"]),
        data_source=str(PORTFOLIO_CONFIG["data_source"]),
        start_date=str(PORTFOLIO_CONFIG["start_date"]),
        end_date=str(PORTFOLIO_CONFIG["end_date"]),
        initial_capital=float(PORTFOLIO_CONFIG["initial_capital"]),
        engine_options=options,
        data_provenance=dict(PORTFOLIO_CONFIG.get("data_provenance") or {{}}) or None,
    )


def main() -> None:
    spec = build_run_spec()
    actual_hash = resolve_run_identity(spec).run_hash
    if actual_hash != EXPECTED_DECLARED_RUN_HASH:
        raise RuntimeError("Embedded run identity changed; regenerate this export")
    result = run_full_backtest(actual_hash[:12], spec)
    print(json.dumps({{
        "run_identity": result.run_identity,
        "portfolio_metrics": result.portfolio_metrics,
        "trade_count": len(result.trades),
    }}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
'''
