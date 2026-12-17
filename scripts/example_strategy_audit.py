from __future__ import annotations

import argparse
import importlib.util
import json
import math
import warnings
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest import AdvancedStrategy, run_backtest_advanced_fast
from photontest.metrics.reporting import calculate_metrics

MANIFEST_PATH = ROOT / "examples" / "MANIFEST.yaml"
FIXTURES = ROOT / "tests" / "fixtures" / "data"
DEFAULT_OUTPUT_DIR = ROOT / "output" / "example_strategy_audit"
REQUIRED_DOC_SECTIONS = ("Idea:", "Mechanism:", "Knobs:", "Not:")
DEFAULT_BOUNDS = {
    "min_trades": 1,
    "min_final_equity": 1.0,
    "max_final_equity": 1_000_000_000.0,
    "max_abs_sharpe": 10.0,
    "max_drawdown_pct": 95.0,
    "initial_equity_tolerance": 0.01,
}


def load_manifest() -> dict[str, Any]:
    return yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))


def collect_maintained_targets(manifest: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    manifest = manifest or load_manifest()
    targets: list[dict[str, Any]] = []
    for entry in manifest.get("entries", []):
        if entry.get("class") != "smoke" or entry.get("audit") == "excluded":
            continue
        rel = str(entry.get("path", "")).replace("\\", "/")
        if not rel.endswith(".py"):
            continue
        for fn_name in entry.get("runtime_callables", []):
            targets.append({"path": rel, "label": str(fn_name), "entry": entry})
    return targets


def target_id(target: dict[str, str]) -> str:
    return f"{target['path']}::{target['label']}"


def _module_from_path(path: Path):
    name = f"_checked_example_audit_{path.stem}_{abs(hash(str(path))) & 0xfffffff}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_DATASET_CACHE: dict[str, pd.DataFrame] = {}


def _read_parquet(path_value: str) -> pd.DataFrame:
    candidate = Path(path_value)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    if not candidate.exists():
        candidate = FIXTURES / path_value
    if not candidate.exists():
        raise FileNotFoundError(f"Fixture does not exist: {path_value}")
    key = str(candidate.resolve())
    if key not in _DATASET_CACHE:
        df = pd.read_parquet(candidate)
        if isinstance(df.index, pd.MultiIndex):
            out = df
        elif "symbol" in df.columns:
            date_col = "date" if "date" in df.columns else df.columns[0]
            out = df.reset_index().set_index([date_col, "symbol"])
        else:
            if df.index.name != "date":
                df.index.name = "date"
            out = df
        _DATASET_CACHE[key] = out.sort_index()
    return _DATASET_CACHE[key]


def _fixture_for_target(target: dict[str, Any]) -> pd.DataFrame:
    policy = target["entry"].get("fixture_policy", {})
    df = _read_parquet(str(policy["dataset"]))
    symbols = policy.get("symbols")
    if symbols and isinstance(df.index, pd.MultiIndex) and "symbol" in df.index.names:
        available = df.index.get_level_values("symbol").astype(str)
        df = df.loc[available.isin([str(value) for value in symbols])]
    if isinstance(df.index, pd.MultiIndex):
        dates = pd.to_datetime(df.index.get_level_values(0))
        mask = np.ones(len(df), dtype=bool)
        if policy.get("start"):
            mask &= dates >= pd.Timestamp(policy["start"])
        if policy.get("end"):
            mask &= dates <= pd.Timestamp(policy["end"])
        df = df.loc[mask]
    return df.sort_index()


def _apply_fixture_symbol_map(obj: Any, policy: dict[str, Any], data: pd.DataFrame) -> None:
    if not isinstance(data.index, pd.MultiIndex) or "symbol" not in data.index.names:
        return
    available = set(data.index.get_level_values("symbol").astype(str).unique())
    symbol_map = {str(k): str(v) for k, v in (policy.get("symbol_map", {}) or {}).items()}
    for strategy in obj if isinstance(obj, list) else [obj]:
        if not isinstance(strategy, AdvancedStrategy):
            continue
        symbols = list(getattr(strategy, "symbols", None) or [])
        if not symbols:
            continue
        mapped = [symbol_map.get(str(symbol), str(symbol)) for symbol in symbols]
        kept = [symbol for symbol in mapped if symbol in available]
        if not kept:
            raise ValueError(f"Fixture policy leaves {strategy.name!r} with no symbols")
        strategy.symbols = kept

def _plausibility(final_equity: float | None, trades: int, sharpe: float | None, cagr: float | None, maxdd: float | None) -> str:
    if final_equity is None or final_equity <= 0:
        return "invalid_equity"
    if trades == 0:
        return "no_trades"
    if maxdd is None or maxdd < 0 or maxdd > 95:
        return "extreme_drawdown"
    if sharpe is not None and abs(sharpe) > 10:
        return "extreme_sharpe"
    if cagr is not None and abs(cagr) > 5.0:
        return "extreme_cagr"
    return "sensible"


def _safe_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


# Trade statistics without a sample are NaN by contract (METRICS_README, 783a1c3d), e.g. AvgWin with no wins.
_SAMPLE_STATS = frozenset({"PctWins", "Expectancy", "Expectancy_1Y", "AvgWin", "AvgLoss", "WinLen", "LossLen",
                           "ProfitFactor", "TharpSQN", "MAE", "MFE"})


def _metric_nonfinite(metrics: dict[str, Any]) -> list[str]:
    return [
        str(key) for key, value in metrics.items()
        if isinstance(value, (int, float, np.number)) and not math.isfinite(float(value))
        and not (key in _SAMPLE_STATS and math.isnan(float(value)))
    ]


def _error(target: dict[str, Any], status: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"path": target["path"], "label": target["label"], "status": status, "error": message, **extra}


def run_target(target: dict[str, Any]) -> dict[str, Any]:
    try:
        module = _module_from_path(ROOT / target["path"])
        entry = target["entry"]
        kwargs = (entry.get("runtime_kwargs", {}) or {}).get(target["label"], {})
        obj = getattr(module, target["label"])(**dict(kwargs or {}))
        data = _fixture_for_target(target)
        policy = entry.get("fixture_policy", {})
        _apply_fixture_symbol_map(obj, policy, data)
        initial_capital = float(entry.get("initial_capital", 100_000.0))

        from photontest.app_services.adapters.photontest_adapter import build_advanced_strategies_from_config
        from photontest.app_services.domain.portfolio_config import PortfolioConfig

        options = {key: value for key, value in dict(getattr(module, "ENGINE_OPTIONS", {}) or {}).items() if key != "engine"}
        if isinstance(obj, PortfolioConfig):
            strategies = build_advanced_strategies_from_config(obj)
            options = {key: value for key, value in obj.engine_options.items() if key != "engine"}
            options["library"] = dict(obj.library)
            initial_capital = float(obj.initial_capital)
            run_input: Any = strategies[0] if len(strategies) == 1 else strategies
        elif isinstance(obj, AdvancedStrategy):
            strategies, run_input = [obj], obj
        elif isinstance(obj, list) and all(isinstance(item, AdvancedStrategy) for item in obj):
            strategies, run_input = list(obj), obj
        else:
            return _error(target, "unsupported_object", f"Unsupported object type: {type(obj).__name__}")

        _apply_fixture_symbol_map(run_input, policy, data)
        if len(strategies) > 1:
            options["return_portfolio"] = True
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = run_backtest_advanced_fast(run_input, data, initial_capital=initial_capital, options=options)

        rows = result if isinstance(result, list) else [result]
        if not rows or not all(isinstance(row, dict) for row in rows):
            return _error(target, "result_shape_error", f"Unexpected result shape: {type(result).__name__}")
        by_name: dict[str, dict[str, Any]] = {}
        for row in rows:
            name = str(row.get("strategy_name") or row.get("name") or "")
            if not name or name in by_name:
                return _error(target, "result_shape_error", "Result rows must have unique strategy names")
            by_name[name] = row
        expected = [str(strategy.name) for strategy in strategies]
        missing = [name for name in expected if name not in by_name]
        portfolio = by_name.get("PORTFOLIO")
        if missing or (len(expected) > 1 and portfolio is None):
            return _error(target, "result_shape_error", f"Missing named rows: {missing}; portfolio={portfolio is not None}")
        base = portfolio or by_name[expected[0]]
        metrics = calculate_metrics(base, periods_per_year=252)
        warning_messages = [str(item.message) for item in caught]
        for row in rows:
            for key in ("engine_warnings", "engine_warning_details", "build_warnings", "build_warning_details", "warning_events"):
                if row.get(key):
                    warning_messages.append(f"{key}={row[key]!r}")
        if warning_messages:
            return _error(target, "engine_warning", "Warnings emitted during the audited run", warnings=warning_messages)
        bad_metrics = _metric_nonfinite(metrics)
        if bad_metrics:
            return _error(target, "nonfinite_metrics", f"Non-finite metrics: {bad_metrics}")

        trades_by_name = {name: len(by_name[name].get("trades") or []) for name in expected}
        trades = sum(trades_by_name.values())
        final_equity = _safe_float(base.get("final_equity"))
        sharpe, cagr, maxdd = (_safe_float(metrics.get(key)) for key in ("Sharpe", "ROR", "MaxDD"))
        bounds = {**DEFAULT_BOUNDS, **dict(entry.get("sanity_bounds", {}) or {})}
        issues: list[str] = []
        if trades < int(bounds["min_trades"]) and not bounds.get("allow_zero_trades"):
            issues.append(f"trades {trades} < {bounds['min_trades']}")
        if final_equity is None or final_equity < float(bounds["min_final_equity"]):
            issues.append("final equity below minimum")
        if final_equity is not None and final_equity > float(bounds["max_final_equity"]):
            issues.append("final equity above maximum")
        if sharpe is not None and abs(sharpe) > float(bounds["max_abs_sharpe"]):
            issues.append("absolute Sharpe above maximum")
        if maxdd is None or maxdd < 0 or maxdd > float(bounds["max_drawdown_pct"]):
            issues.append("drawdown outside bounds")
        curve = base.get("equity_curve") or (rows[0].get("portfolio_equity_curve") if rows else None)
        if curve is None:
            issues.append("account equity curve missing")
        else:
            curve_array = np.asarray(curve, dtype=float)
            if curve_array.ndim != 1 or not curve_array.size or not np.isfinite(curve_array).all():
                issues.append("account equity curve is empty or non-finite")
            elif abs(float(curve_array[0]) - initial_capital) > float(bounds["initial_equity_tolerance"]):
                issues.append("account curve does not start at initial capital")
        doc = str(getattr(module, "__doc__", "") or "")
        missing_doc = [section for section in REQUIRED_DOC_SECTIONS if section.lower() not in doc.lower()]
        if missing_doc:
            issues.append(f"docstring missing {missing_doc}")
        return {
            "path": target["path"], "label": target["label"], "status": "ok" if not issues else "sanity_error",
            "plausibility": _plausibility(final_equity, trades, sharpe, cagr, maxdd),
            "sanity": "ok" if not issues else "failed", "docstring_status": "ok" if not missing_doc else "missing_sections",
            "trades": trades, "trades_by_name": trades_by_name, "final_equity": final_equity,
            "sharpe": sharpe, "cagr_pct": None if cagr is None else cagr * 100.0, "maxdd_pct": maxdd,
            "issues": issues,
        }
    except Exception as exc:
        return _error(target, "run_error", repr(exc))

def run_maintained_audit() -> list[dict[str, Any]]:
    return [run_target(target) for target in collect_maintained_targets()]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "targets": len(rows),
        "ok": sum(1 for row in rows if row.get("status") == "ok"),
        "run_error": sum(1 for row in rows if row.get("status") == "run_error"),
        "sensible": sum(1 for row in rows if row.get("plausibility") == "sensible"),
        "non_sensible": sum(1 for row in rows if row.get("status") != "ok" or row.get("plausibility") != "sensible"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the maintained runnable example cohort.")
    parser.add_argument("--json-out", type=Path, default=DEFAULT_OUTPUT_DIR / "maintained_example_audit.json")
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_OUTPUT_DIR / "maintained_example_audit.csv")
    parser.add_argument("--fail-on-non-sensible", action="store_true")
    args = parser.parse_args(argv)

    rows = run_maintained_audit()
    summary = summarize(rows)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.csv_out, index=False)

    print(json.dumps({"summary": summary, "json": str(args.json_out), "csv": str(args.csv_out)}, indent=2))

    if args.fail_on_non_sensible and summary["non_sensible"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())