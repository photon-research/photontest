"""AgentSession: stateful wrapper for headless backtesting workflows."""
from __future__ import annotations
import dataclasses
import json
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from photontest.app_services.domain.models import RunSpec, ResultModel, RunStatus
from photontest.app_services.domain.portfolio_config import PortfolioConfig, StrategyConfig
from photontest.app_services.services.run_manager import RunManager
from photontest.app_services.services.result_store import ResultStore
from photontest.app_services.services.data_catalog import (
    DataCatalog,
    get_catalog as get_data_catalog,
)
from photontest.app_services.services.portfolio_store import get_portfolio_store
from photontest.app_services.services.data_quality import UniverseStore, SymbolUniverse
from photontest.app_services.services.run_spec_builder import build_run_spec_from_portfolio
from photontest.local_security import resolve_within_roots
from photontest.result_helpers import strategy_answer
from photontest.app_services.services.engine_options_schema import sanitize_engine_options, normalize_engine_name
from photontest.app_services.adapters.photontest_adapter import (
    validate_portfolio_config,
    load_data,
    load_timeframe_sources,
    build_strategies_from_config,
    probe_entry_signal_matches,
)

# Module-level singleton for universe store
_universe_store: Optional[UniverseStore] = None
def _get_universe_store() -> UniverseStore:
    global _universe_store
    if _universe_store is None:
        _universe_store = UniverseStore()
    return _universe_store

# Module-level singleton for result store (shared across sessions)
_result_store: Optional[ResultStore] = None
def _get_result_store() -> ResultStore:
    global _result_store
    if _result_store is None:
        _result_store = ResultStore()
    return _result_store


# Max OptimizeResult/WFOResult objects kept in the in-process optimize cache. These objects can be
# large (captured per-trial returns), so an unbounded cache in a long-lived session is a memory leak.
# The cache is a fast-path layered ON TOP of the durable store; eviction only forces a re-run, never
# a wrong answer (fail-soft, not fail-open). Volatile by design: cleared on process restart.
_OPTIMIZE_CACHE_MAX_ENTRIES = 64


class _BoundedLRUCache:
    """Tiny insertion/access-ordered LRU map for optimize results.

    Bounds the number of retained entries to ``max_entries`` so a long-lived session that runs many
    optimizations cannot grow memory without limit. ``get`` marks recency so an id under active
    recompute is not evicted out from under a caller; ``__setitem__`` evicts the least-recently-used
    entry once over capacity. Supports the small dict-like surface the session uses
    (``cache[k] = v``, ``cache.get(k)``, ``k in cache``, ``len(cache)``)."""

    def __init__(self, max_entries: int = _OPTIMIZE_CACHE_MAX_ENTRIES):
        self._max = max(1, int(max_entries))
        self._data: "OrderedDict[str, Any]" = OrderedDict()

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = value
        while len(self._data) > self._max:
            self._data.popitem(last=False)  # evict least-recently-used

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._data:
            return default
        self._data.move_to_end(key)  # touch recency
        return self._data[key]

    def __contains__(self, key: object) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)


def _normalize_flexdata_request(
    data_source: str,
    effective_engine_options: Dict[str, Any],
    symbols_include: Optional[List[str]],
    symbols_exclude: Optional[List[str]],
) -> tuple[str, Dict[str, Any], Optional[List[str]], Optional[List[str]], List[str]]:
    """Normalize flexdata symbols/universe arguments to avoid mutual-exclusion errors."""
    notes: List[str] = []
    ds = str(data_source or "").strip()
    opts = dict(effective_engine_options or {})
    if not ds.lower().startswith("flexdata"):
        return ds, opts, symbols_include, symbols_exclude, notes
    has_universe = (
        opts.get("flexdata_universe") is not None
        or opts.get("flexdata_universe_kwargs") is not None
    )
    if not has_universe:
        return ds, opts, symbols_include, symbols_exclude, notes
    if ds.lower().startswith("flexdata:"):
        ds = "flexdata"
        notes.append("Normalized data_source to 'flexdata' because flexdata_universe is set.")
    if symbols_include:
        symbols_include = None
        notes.append("Ignored symbols_include because flexdata_universe and symbols are mutually exclusive.")
    if opts.get("symbols_include") is not None:
        opts["symbols_include"] = None
        notes.append("Cleared engine_options.symbols_include because flexdata_universe is set.")
    return ds, opts, symbols_include, symbols_exclude, notes


def _resolve_objective(objective: str):
    """Map a research objective name to what the optimizer expects.

    'final_equity'/'final_capital' are read from the result dict via a callable (they are NOT
    MetricsCalculator keys). Everything else is handed to the optimizer's preset-aware
    ``resolve_objective`` so named presets (e.g. 'car_mdd' -> MAR, 'sortino' -> Sortino) map to their
    verified metrics key, and any other string stays a raw metric key (today's behaviour)."""
    key = str(objective or "").strip()
    if key.lower() in {"final_equity", "final_capital", "finalequity"}:
        return lambda metrics, result: result.get("final_equity")
    from photontest.research.optimizer import resolve_objective as _resolve
    return _resolve(key or "Sharpe")


# --- Durable honest-N TrialRegistry wiring (R1.3) --------------------------------------------
# DSR penalizes selection bias by the number of trials N. The in-memory optimize cache is
# process-volatile, so it undercounts N across restarts / related sweeps (an optimistic, unsafe
# DSR). We record every trial config into the durable cross-session TrialRegistry under the SAME
# semantic experiment key PhotonDesk uses (strategy identity | param-space hash | objective | data
# fingerprint), then thread the accumulated count into the gate as n_trials_override.


def _open_trial_registry(path: Optional[str]):
    """The TrialRegistry at ``path``, else the one the CLI and PhotonDesk also use; in memory when that is switched off
    (lazy import keeps the core optional for boot)."""
    from photontest.research.trial_registry import TrialRegistry, default_registry_path
    return TrialRegistry(default_registry_path() if path is None else path)


def _strategy_identity(config) -> dict:
    """Stable strategy identity for the honest-N key: the strategies + engine_options the param-space
    sweeps over (independent of the data window). Mirrors PhotonDesk's optimizer_service so an
    agent/MCP run and a Desk run over the same experiment share the SAME key."""
    cfg = config.to_dict() if hasattr(config, "to_dict") else dict(config or {})
    return {
        "strategies": cfg.get("strategies", []),
        "engine_options": cfg.get("engine_options", {}),
    }


def _data_identity(config, data_source, start_date, end_date) -> dict:
    """Stable data identity for the honest-N key: the EFFECTIVE data source + date window the trials
    were scored on (the run_optimize overrides take precedence over the portfolio defaults), so a
    re-run on the SAME data accumulates N and a different window does not."""
    cfg = config.to_dict() if hasattr(config, "to_dict") else dict(config or {})
    return {
        "data_source": data_source if data_source is not None else cfg.get("data_source"),
        "start_date": start_date if start_date is not None else cfg.get("start_date"),
        "end_date": end_date if end_date is not None else cfg.get("end_date"),
    }


@dataclass
class AgentSessionConfig:
    """Configuration for an AgentSession."""
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    timeout_seconds: float = 300.0  # Max wait for a single run
    poll_interval: float = 0.5  # Polling interval for run status
    use_portfolio_config: bool = True  # Use real strategies (not demo)
    permissions: str = "write_safe"  # read_only | write_safe | destructive
    live_mutations_enabled: bool = False
    # Durable namespace for caller-provided run idempotency keys. MCP supplies
    # a stable workspace/caller scope; direct users can opt in explicitly.
    idempotency_scope: Optional[str] = None
    # Durable honest-N TrialRegistry path (R1.3). None -> env PHOTONTEST_TRIAL_REGISTRY_PATH, else a
    # default under the photontest data dir. Injectable so tests/sandboxes don't share a global DB.
    trial_registry_path: Optional[str] = None
    # Explicit filesystem roots for direct dataset inspection. None uses the
    # process catalog; callers must opt a temporary or external directory in.
    data_roots: Optional[tuple[str, ...]] = None

    def __post_init__(self) -> None:
        if self.permissions not in {"read_only", "write_safe", "destructive"}:
            raise ValueError(
                "permissions must be one of: read_only, write_safe, destructive"
            )
        if not isinstance(self.live_mutations_enabled, bool):
            raise ValueError("live_mutations_enabled must be a bool")
        if self.idempotency_scope is not None and not self.idempotency_scope.strip():
            raise ValueError("idempotency_scope must not be blank")
        if self.data_roots is not None and any(
            not str(root).strip() for root in self.data_roots
        ):
            raise ValueError("data_roots entries must not be blank")

class AgentSession:
    """Headless session for agentic backtest workflows.
    Wraps RunManager/ResultStore/DataCatalog with a clean API.
    """
    def __init__(self, config: Optional[AgentSessionConfig] = None):
        self.config = config or AgentSessionConfig()
        self.session_id = self.config.session_id
        self._result_store: ResultStore = _get_result_store()
        self._run_manager = RunManager(self._result_store)
        self._data_catalog = (
            DataCatalog(list(self.config.data_roots))
            if self.config.data_roots is not None
            else get_data_catalog()
        )
        self._portfolio_store = get_portfolio_store()
        self._universe_store = _get_universe_store()
        self._history: List[Dict[str, Any]] = []
        self._created_at = datetime.now().isoformat()
        # Track run_id → events for log retrieval
        self._run_events: Dict[str, List[str]] = {}
        # optimization_id -> (OptimizeResult | WFOResult) so run_overfitting_gate can recompute a
        # verdict without re-running the sweep. Only honest-N trial lineage is durable (through the
        # TrialRegistry below); these result objects and their ids are deliberately process-local.
        # BOUNDED (LRU, _OPTIMIZE_CACHE_MAX_ENTRIES) + volatile: cleared on process restart, never
        # shared across sessions. Eviction only forces a re-run, never a wrong verdict (fail-soft).
        self._optimize_cache = _BoundedLRUCache(_OPTIMIZE_CACHE_MAX_ENTRIES)

    # --- Data tools ---
    def list_datasets(self, pattern: str = "*") -> List[Dict[str, Any]]:
        """List available datasets. Returns [{path, name, size_mb, modified}]."""
        files = self._data_catalog.scan()
        # Filter by pattern if not "*"
        if pattern != "*":
            import fnmatch
            files = [f for f in files if fnmatch.fnmatch(f.name, pattern)]
        return [
            {"path": str(f.path), "name": f.name, "size_mb": round(f.size_bytes / 1e6, 2), "modified": f.modified_at.isoformat()}
            for f in files
        ]

    def describe_dataset(self, path: str) -> Dict[str, Any]:
        """Get schema/stats for a dataset."""
        try:
            info = self._data_catalog.get_detailed_info(path)
        except FileNotFoundError:
            raise ValueError(f"Dataset not found: {path}")
        dr = getattr(info, "date_range", None)
        start = dr[0] if isinstance(dr, tuple) and len(dr) == 2 else None
        end = dr[1] if isinstance(dr, tuple) and len(dr) == 2 else None
        return {
            "path": str(info.path),
            "name": info.name,
            "size_mb": round(info.size_bytes / 1e6, 2),
            "symbols": info.symbols or [],
            "symbol_count": info.symbol_count,
            "date_range": {"start": start, "end": end},
            "columns": info.columns or [],
            "row_count": info.row_count,
            # True: symbols and dates were read from the first rows only (very large file).
            "sampled": bool(getattr(info, "sampled", False)),
        }

    def preview_dataset(self, path: str, rows: int = 10) -> List[Dict[str, Any]]:
        """Preview first N rows of a dataset."""
        rows_i = int(rows or 10)
        rows_i = max(1, min(rows_i, 200))
        df = self._data_catalog.preview_data(path, n_rows=rows_i)
        try:
            df = df.head(rows_i)
        except Exception:
            pass
        try:
            df = df.reset_index()
        except Exception:
            pass
        return df.to_dict(orient="records")

    # --- Expression reference tools ---
    def get_expression_reference(self, include_patterns: bool = True, mode: str = "full") -> Dict[str, Any]:
        """Return a structured reference of supported expression syntax."""
        from photontest.app_services.services.expression_validator import get_expression_reference
        return get_expression_reference(include_patterns=bool(include_patterns), mode=str(mode or "full"))

    # --- Portfolio tools ---
    def list_portfolios(self, include_demos: bool = True) -> List[Dict[str, Any]]:
        """List available portfolios."""
        portfolios = self._portfolio_store.list_portfolios(include_demos=include_demos)
        return [{"name": p.name, "description": p.description, "strategies": len(p.strategies)} for p in portfolios]

    def get_portfolio(self, name: str) -> Optional[PortfolioConfig]:
        """Get a portfolio by name."""
        return self._portfolio_store.get(name)

    def save_portfolio(self, config: PortfolioConfig) -> str:
        """Save a portfolio. Returns path."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        path = self._portfolio_store.save(config)
        return str(path)

    def validate_portfolio(self, config: PortfolioConfig) -> Dict[str, Any]:
        """Validate a portfolio config. Returns {valid, errors, warnings}."""
        engine = normalize_engine_name((config.engine_options or {}).get("engine"))
        return validate_portfolio_config(config, engine=engine)

    def probe_signals(
        self,
        portfolio_config: PortfolioConfig,
        data_source: str,
        start_date: str,
        end_date: str,
        max_dates: int = 1500,
        symbols_include: Optional[List[str]] = None,
        symbols_exclude: Optional[List[str]] = None,
        max_symbols: int = 50,
        engine_options: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Probe entry-signal match counts on sampled data.

        Returns:
            {total_bars, entry_matches, match_rate, ...} or {error: ...}
        """
        try:
            if engine_options is not None and not isinstance(engine_options, dict):
                return {"error": "engine_options must be an object/dict when provided"}
            # Build engine_options for load_data filtering.
            raw_probe_opts: Dict[str, Any] = {}
            if getattr(portfolio_config, "engine_options", None):
                raw_probe_opts.update(portfolio_config.engine_options or {})
            if engine_options:
                raw_probe_opts.update(engine_options)
            engine_opts, opt_warnings, opt_errors = sanitize_engine_options(raw_probe_opts, fill_defaults=False)
            if opt_errors:
                return {"error": f"Engine options error: {opt_errors[0]}"}
            if self.config.permissions == "read_only":
                # A read-only probe reads what is stored: no FlexData sync, no file outside the data roots.
                engine_opts["flexdata_kwargs"] = {**(engine_opts.get("flexdata_kwargs") or {}), "sync": False}
                if Path(data_source).suffix.lower() in DataCatalog.SUPPORTED_FORMATS:
                    data_source = str(resolve_within_roots(data_source, self._data_catalog.list_directories()))
            if symbols_include is not None:
                engine_opts["symbols_include"] = symbols_include
            if symbols_exclude is not None:
                engine_opts["symbols_exclude"] = symbols_exclude
            data_source, engine_opts, symbols_include, symbols_exclude, notes = _normalize_flexdata_request(
                data_source, engine_opts, symbols_include, symbols_exclude
            )

            # Safety default: probing binancevision with no symbol filter can be slow.
            if (
                data_source.startswith("binancevision:")
                and not engine_opts.get("symbols_include")
                and max_symbols
            ):
                try:
                    from photontest.data_sources.binance_vision import BinanceVisionProvider
                    market = data_source.replace("binancevision:", "").lower() or "um"
                    provider = BinanceVisionProvider(market=market)
                    info = provider.describe_cache()
                    if info.symbols:
                        engine_opts["symbols_include"] = info.symbols[: int(max_symbols)]
                except Exception:
                    pass

            spec = RunSpec(
                portfolio_config.name,
                data_source,
                start_date,
                end_date,
                engine_options={
                    "use_portfolio_config": True,
                    "portfolio_config_json": portfolio_config.to_json(),
                    **engine_opts,
                },
            )
            df = load_data(spec, emit_progress=lambda e: None)
            timeframe_sources = load_timeframe_sources(
                spec, emit_progress=lambda e: None
            )
            strategies = build_strategies_from_config(portfolio_config)
            if not strategies:
                return {"error": "No strategies in portfolio_config"}
            probe_options = dict(engine_opts)
            if timeframe_sources:
                probe_options["tf_data"] = timeframe_sources
            if getattr(portfolio_config, "library", None):
                library = dict(portfolio_config.library)
                library.update(dict(probe_options.get("library") or {}))
                probe_options["library"] = library
            if getattr(portfolio_config, "data_definitions", None):
                data_definitions = dict(portfolio_config.data_definitions)
                data_definitions.update(
                    dict(probe_options.get("data_definitions") or {})
                )
                probe_options["data_definitions"] = data_definitions
            if getattr(portfolio_config, "sessions", None):
                sessions = dict(portfolio_config.sessions)
                sessions.update(dict(probe_options.get("sessions") or {}))
                probe_options["sessions"] = sessions
            probes = [
                {"strategy": str(strategy.name),
                 **probe_entry_signal_matches(strategy, df, max_dates=max_dates, engine_options=probe_options)}
                for strategy in strategies
            ]
            failed = next((p for p in probes if p.get("error")), None)
            if failed is not None:
                return {"error": f"{failed['strategy']}: {failed['error']}"}
            total_bars = probes[0]["total_bars"]
            entry_matches = sum(p["entry_matches"] for p in probes)
            probe = {
                "total_bars": total_bars,
                "entry_matches": entry_matches,
                "match_rate": entry_matches / (total_bars * len(probes)) if total_bars else 0.0,
                "symbols_with_matches": max(p["symbols_with_matches"] for p in probes),
                "total_symbols": probes[0]["total_symbols"],
                "sampled": probes[0]["sampled"],
                "strategies": probes,
            }
            if engine_opts.get("symbols_include"):
                probe["symbols_include_used"] = engine_opts["symbols_include"][:10]
                probe["symbols_include_used_count"] = len(engine_opts["symbols_include"])
            if opt_warnings:
                probe["engine_option_warnings"] = opt_warnings
            if notes:
                probe["normalization_notes"] = notes
            return probe
        except Exception as e:
            return {"error": str(e)}

    # --- Universe tools ---
    def list_universes(self) -> List[Dict[str, Any]]:
        """List all saved symbol universes."""
        return self._universe_store.list_all()

    def get_universe(self, name: str) -> Optional[Dict[str, Any]]:
        """Get a universe by name. Returns {name, description, symbols, created_at}."""
        universe = self._universe_store.load(name)
        if universe:
            return universe.to_dict()
        return None

    def save_universe(self, name: str, symbols: List[str], description: str = "") -> None:
        """Save a symbol universe."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        universe = SymbolUniverse(name=name, description=description, symbols=set(symbols))
        self._universe_store.save(universe)

    def delete_universe(self, name: str) -> bool:
        """Delete a universe. Requires destructive permissions."""
        if self.config.permissions != "destructive":
            raise PermissionError("Destructive permission required")
        return self._universe_store.delete(name)

    def resolve_universe(self, name: str) -> List[str]:
        """Resolve a universe name to a list of symbols."""
        universe = self._universe_store.load(name)
        if not universe:
            raise ValueError(f"Universe not found: {name}")
        return sorted(universe.symbols)

    def build_universe_from_data(
        self,
        data_source: str,
        start_date: str,
        end_date: str,
        score_by: str = "avg_dollar_volume",
        top_n: int = 50,
        min_coverage_pct: float = 0.8,
    ) -> Dict[str, Any]:
        """Build a dynamic universe from dataset. Returns {symbols, definition, stats}.
        
        Supports:
        - CSV files: /path/to/file.csv
        - Binance Vision: binancevision:um or binancevision:spot
        """
        from photontest import load_crypto_csv
        from photontest.universe import select_top_symbols_by_score
        
        # Load data based on source type
        if data_source.startswith("binancevision:"):
            from photontest.data_sources.binance_vision import BinanceVisionProvider
            market = data_source.replace("binancevision:", "").lower() or "um"
            if market not in ("um", "spot"):
                raise ValueError(f"Unknown Binance Vision market: {market}")
            provider = BinanceVisionProvider(market=market)
            try:
                df = provider.load(start_date=start_date, end_date=end_date)
            except ValueError as e:
                raise ValueError(f"No cached Binance Vision data. Sync first with sync_binancevision_daily(). Error: {e}")
        elif data_source.endswith(".csv"):
            df = load_crypto_csv(data_source)
            # Filter date range for CSV
            if hasattr(df.index, 'get_level_values'):
                dates = df.index.get_level_values('date')
                mask = (dates >= start_date) & (dates <= end_date)
                df = df.loc[mask]
        else:
            raise ValueError(f"Unsupported data source for universe building: {data_source}")
        
        if not hasattr(df.index, 'get_level_values'):
            raise ValueError("Dataset must have MultiIndex (date, symbol)")
        
        # Use core universe selection
        top_symbols, stats = select_top_symbols_by_score(
            df,
            score_by=score_by,
            top_n=top_n,
            min_coverage_pct=min_coverage_pct,
        )
        return {
            "symbols": top_symbols,
            "definition": {
                "data_source": data_source,
                "start_date": start_date,
                "end_date": end_date,
                "score_by": score_by,
                "top_n": top_n,
                "min_coverage_pct": min_coverage_pct,
            },
            "stats": stats,
        }
    
    def sync_binancevision_daily(
        self,
        market: str = "um",
        start_date: str = None,
        end_date: str = None,
        symbols: Optional[List[str]] = None,
        include_funding_rates: bool = False,
    ) -> Dict[str, Any]:
        """Sync Binance Vision daily kline data to local cache.
        
        Args:
            market: "um" (USDT-M futures) or "spot"
            start_date: Start date YYYY-MM-DD (default: 1 year ago)
            end_date: End date YYYY-MM-DD (default: yesterday)
            symbols: List of symbols to sync (None = all available)
            include_funding_rates: If True, also sync funding rates (UM only; requires ccxt)
        
        Returns:
            Dict with sync report details
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        from datetime import date, timedelta
        from photontest.data_sources.binance_vision import BinanceVisionProvider
        
        if market not in ("um", "spot"):
            raise ValueError(f"Invalid market: {market}. Use 'um' or 'spot'.")
        
        # Default dates
        if start_date is None:
            start_date = (date.today() - timedelta(days=365)).strftime("%Y-%m-%d")
        if end_date is None:
            end_date = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        
        provider = BinanceVisionProvider(market=market)
        report = provider.ensure_synced(
            start_date=start_date,
            end_date=end_date,
            symbols=symbols,
            include_funding_rates=bool(include_funding_rates),
        )
        
        return {
            "success": report.success,
            "symbols_synced": report.symbols_synced,
            "symbols_failed": report.symbols_failed,
            "files_written": report.files_written,
            "elapsed_seconds": round(report.elapsed_seconds, 2),
            "errors": report.errors[:5] if report.errors else [],
            "warnings": report.warnings[:5] if report.warnings else [],
        }

    def sync_binancevision_full_history(
        self,
        market: str = "um",
        symbols: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Sync full history (market genesis → yesterday) for Binance Vision.

        Notes:
        - For UM perps, a practical genesis default is 2019-01-01.
        - End date is clamped to yesterday by the provider.
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        from datetime import date, timedelta
        if market not in ("um", "spot"):
            raise ValueError(f"Invalid market: {market}. Use 'um' or 'spot'.")
        start_date = "2019-01-01" if market == "um" else "2017-01-01"
        end_date = (date.today() - timedelta(days=1)).strftime("%Y-%m-%d")
        return self.sync_binancevision_daily(market=market, start_date=start_date, end_date=end_date, symbols=symbols)
    
    def list_binancevision_symbols(
        self,
        market: str = "um",
        quote_asset: str = "USDT",
    ) -> Dict[str, Any]:
        """List available symbols from Binance Vision.
        
        Args:
            market: "um" (USDT-M futures) or "spot"
            quote_asset: Quote asset filter (default: "USDT")
        
        Returns:
            Dict with symbols list and count
        """
        from photontest.data_sources.binance_vision import BinanceVisionProvider
        
        if market not in ("um", "spot"):
            raise ValueError(f"Invalid market: {market}. Use 'um' or 'spot'.")
        
        provider = BinanceVisionProvider(market=market)
        symbols = provider.list_symbols(quote_asset=quote_asset)
        
        return {
            "market": market,
            "quote_asset": quote_asset,
            "symbols": symbols,
            "count": len(symbols),
        }
    
    def describe_binancevision_cache(self, market: str = "um") -> Dict[str, Any]:
        """Describe the local Binance Vision cache state.
        
        Args:
            market: "um" (USDT-M futures) or "spot"
        
        Returns:
            Dict with cache info (symbols, date range, disk usage, etc.)
        """
        from photontest.data_sources.binance_vision import BinanceVisionProvider
        
        if market not in ("um", "spot"):
            raise ValueError(f"Invalid market: {market}. Use 'um' or 'spot'.")
        
        provider = BinanceVisionProvider(market=market)
        info = provider.describe_cache()
        
        return {
            "market": info.market,
            "interval": info.interval,
            "symbols_count": len(info.symbols),
            "symbols_sample": info.symbols[:10] if info.symbols else [],
            "date_range": list(info.date_range) if info.date_range else None,
            "total_bars": info.total_bars,
            "disk_mb": round(info.disk_bytes / 1024 / 1024, 2),
            "last_sync_at": info.last_sync_at,
        }

    def bootstrap_binancevision_seed(self, market: str = "um", seed_csv_path: Optional[str] = None) -> Dict[str, Any]:
        """Initialize Binance Vision cache from bundled seed dataset (instant).

        This is meant to make crypto strategy testing possible immediately after installation.
        It does NOT replace full-history sync; it provides a baseline dataset quickly.
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        from photontest.data_sources.binance_vision_seed import ensure_seed_cache_initialized
        return ensure_seed_cache_initialized(market=market, seed_csv_path=seed_csv_path)

    def build_bundled_binancevision_parquet(
        self,
        market: str = "um",
        top_n: int = 200,
        years: int = 5,
        out_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build/update repo `data/` bundled parquet from the local Binance Vision cache."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        from photontest.data_sources.bundled_binancevision import build_bundled_from_cache
        return build_bundled_from_cache(market=market, top_n=top_n, years=years, out_path=out_path)

    # --- Run tools ---
    def start_run(
        self,
        portfolio_name: str,
        data_source: str,
        start_date: str,
        end_date: str,
        initial_capital: Optional[float] = None,
        symbols_include: Optional[List[str]] = None,
        symbols_exclude: Optional[List[str]] = None,
        portfolio_config: Optional[PortfolioConfig] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> str:
        """Start a backtest run asynchronously. Returns run_id.
        
        Uses shared run_spec_builder for consistent behavior with GUI/batch.
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        if idempotency_key is not None:
            idempotency_key = str(idempotency_key).strip()
            if not idempotency_key or len(idempotency_key) > 128:
                raise ValueError("idempotency_key must contain 1 to 128 characters")
        # Resolve portfolio config (caller-provided or from store)
        config = portfolio_config
        if config is None:
            config = self._portfolio_store.get(portfolio_name)
        if config is None:
            raise ValueError(f"Portfolio not found: {portfolio_name}")
        run_overrides = dict(engine_options or {})
        effective_for_detection: Dict[str, Any] = {}
        if getattr(config, "engine_options", None):
            effective_for_detection.update(config.engine_options or {})
        if run_overrides:
            effective_for_detection.update(run_overrides)
        data_source, normalized_opts, symbols_include, symbols_exclude, notes = _normalize_flexdata_request(
            data_source, effective_for_detection, symbols_include, symbols_exclude
        )
        if normalized_opts.get("symbols_include") is None and "symbols_include" in run_overrides:
            run_overrides["symbols_include"] = None
        
        # Build extra engine options from agent-specific params
        extra_opts: Dict[str, Any] = {}
        if symbols_include:
            extra_opts["symbols_include"] = symbols_include
        if symbols_exclude:
            extra_opts["symbols_exclude"] = symbols_exclude
        
        # Use shared builder (handles merge, sanitize, reserved keys)
        spec, warnings, errors = build_run_spec_from_portfolio(
            config,
            run_overrides=run_overrides or None,
            extra_options=extra_opts if extra_opts else None,
            data_source_override=data_source,
            start_date_override=start_date,
            end_date_override=end_date,
            initial_capital_override=initial_capital,
        )
        
        if errors:
            raise ValueError(f"Engine options error: {errors[0]}")
        
        # Capture events for logging
        events: List[str] = []
        def on_event(e):
            events.append(str(e))
        created = True
        if idempotency_key is None:
            record = self._run_manager.start_run(spec, on_event=on_event, mode="backtest")
        else:
            scope = self.config.idempotency_scope or self.session_id
            payload_sha256 = spec.payload_sha256()
            record, created = self._run_manager.start_run_idempotent(
                spec,
                scope=scope,
                idempotency_key=idempotency_key,
                payload_sha256=payload_sha256,
                on_event=on_event,
                mode="backtest",
            )
        run_id = record.run_id
        self._run_events.setdefault(run_id, events)
        from dataclasses import asdict
        hist = {"action": "start_run", "run_id": run_id, "spec": asdict(spec), "ts": datetime.now().isoformat()}
        if warnings:
            hist["build_warnings"] = list(warnings)
        if notes:
            hist["normalization_notes"] = notes
        if idempotency_key is not None:
            hist["idempotency_key"] = idempotency_key
            hist["idempotency_reused"] = not created
        self._history.append(hist)
        return run_id

    def store_result(self, model: ResultModel, *, name: str, source_path: str,
                     initial_capital: Optional[float] = None, notes: str = "",
                     batch_id: Optional[str] = None) -> str:
        """Save a result computed in this process (an RTS Test or sweep variant) as a completed run.

        The run then answers get_run_* like any other run. Returns its run id.
        """
        from datetime import timezone
        from photontest.app_services.domain.models import ProvenanceType, RunProvenance

        dates = model.equity_dates or []
        curve = (model.equity_curves or {}).get("Combined") or []
        capital = initial_capital if initial_capital is not None else (float(curve[0]) if curve else 100_000.0)
        spec = RunSpec(
            portfolio_name=name, data_source=str(source_path),
            start_date=str(dates[0])[:10] if dates else "1900-01-01",
            end_date=str(dates[-1])[:10] if dates else "2100-01-01",
            initial_capital=float(capital), tags=["rts"], notes=notes,
        )
        provenance = RunProvenance(type=ProvenanceType.BATCH if batch_id else ProvenanceType.MANUAL,
                                   batch_id=batch_id, notes=notes)
        record = self._result_store.create_run(spec, provenance=provenance)
        model.run_id = record.run_id
        self._result_store.save_result(record.run_id, model)
        now = datetime.now(timezone.utc)
        record.status = RunStatus.COMPLETED
        record.started_at = record.finished_at = now
        record.duration_secs = 0.0
        record.progress_pct = 100.0
        record.progress_phase = "persist"
        self._result_store.update_run(record)
        self._history.append({"action": "start_run", "run_id": record.run_id, "spec": dataclasses.asdict(spec),
                              "ts": datetime.now().isoformat()})
        return record.run_id

    def get_run_status(self, run_id: str) -> Dict[str, Any]:
        """Get status of a run. Returns {status, progress_pct, phase, error}."""
        record = self._result_store.get_run(run_id)
        if not record:
            return {"status": "not_found", "progress_pct": 0, "phase": "", "error": f"Run {run_id} not found"}
        return {
            "status": record.status.value if hasattr(record.status, 'value') else str(record.status),
            "progress_pct": record.progress_pct or 0,
            "phase": record.progress_phase or "",
            "error": record.error_message,
        }

    def cancel_run(self, run_id: str) -> Dict[str, Any]:
        """Cancel an active local run; completed or unknown runs are left unchanged."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        cancelled = self._run_manager.cancel_run(run_id)
        return {
            "run_id": run_id,
            "cancelled": bool(cancelled),
            **self.get_run_status(run_id),
        }

    def wait_for_run(self, run_id: str, timeout: Optional[float] = None) -> Dict[str, Any]:
        """Block until run completes or times out. Returns final status."""
        timeout = self.config.timeout_seconds if timeout is None else timeout
        deadline = time.time() + timeout
        terminal_statuses = ("completed", "failed", "cancelled", "not_found")
        while time.time() < deadline:
            status = self.get_run_status(run_id)
            if status["status"] in terminal_statuses:
                return status
            time.sleep(self.config.poll_interval)
        return {"status": "timeout", "progress_pct": 0, "phase": "unknown", "error": f"Timed out after {timeout}s"}

    def get_run_result(self, run_id: str) -> Optional[ResultModel]:
        """Get full result model for a completed run."""
        return self._result_store.load_result(run_id)

    def get_run_artifact_reference(self, run_id: str) -> Optional[Dict[str, str]]:
        record = self._result_store.get_run(run_id)
        if record is None or not record.artifact_path:
            return None
        return {"kind": "run_artifacts", "path": str(record.artifact_path)}

    def get_run_metrics(self, run_id: str) -> Dict[str, Any]:
        """Get just the metrics dict for a run."""
        result = self.get_run_result(run_id)
        if not result:
            return {}
        out = dict(result.portfolio_metrics)
        if result.strategy_metrics and len(result.strategy_metrics) > 1:
            answer = strategy_answer(result.strategy_metrics, result.strategy_percent)
            out.update(_strategy_metrics=answer["strategies"], _percentages=answer["percentages"])
        return out

    def get_run_logs(self, run_id: str, limit: Optional[int] = 500) -> List[str]:
        """Get log lines for a run (from persisted file or in-memory capture).

        For safety, returns only the tail by default. Pass limit=None to return all lines.
        """
        # Try reading from persisted file first
        record = self._result_store.get_run(run_id)
        if record and record.artifact_path:
            log_path = Path(record.artifact_path) / "worker_events.jsonl"
            if log_path.exists():
                try:
                    lines = log_path.read_text().strip().split("\n")
                    if limit is None:
                        return lines
                    lim = max(1, int(limit))
                    return lines[-lim:] if len(lines) > lim else lines
                except Exception:
                    pass
        # Fallback to in-memory capture
        lines = self._run_events.get(run_id, [])
        if limit is None:
            return lines
        lim = max(1, int(limit))
        return lines[-lim:] if len(lines) > lim else lines

    def list_runs(self, limit: int = 20) -> List[Dict[str, Any]]:
        """List recent runs from this session."""
        return [h for h in self._history if h["action"] == "start_run"][-limit:]

    # --- Charts and Reports ---
    def generate_equity_chart_html(
        self,
        run_id: str,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate an interactive equity curve chart as standalone HTML (no Kaleido needed)."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        equity = result.equity_curves.get("Combined", [])
        dates = result.equity_dates
        if not equity or not dates:
            return {"error": "No equity data available"}
        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates, y=equity, mode="lines", name="Equity", line=dict(color="#90caf9", width=2)))
            drawdowns = result.drawdowns.get("Combined", [])
            if drawdowns:
                fig.add_trace(go.Scatter(x=dates, y=[d * 100 for d in drawdowns], mode="lines", name="Drawdown %", yaxis="y2",
                                         line=dict(color="#e57373", width=1)))
            fig.update_layout(
                title=f"Equity Curve - Run {run_id[:8]}",
                template="plotly_dark",
                height=420,
                margin=dict(l=50, r=50, t=60, b=40),
                yaxis=dict(title="Equity"),
                yaxis2=dict(title="Drawdown %", overlaying="y", side="right", showgrid=False),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            if output_path is None:
                record = self._result_store.get_run(run_id)
                if record and record.artifact_path:
                    out_dir = Path(record.artifact_path)
                else:
                    out_dir = Path.home() / ".local" / "share" / "photontest_gui" / "charts"
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(out_dir / f"equity_{run_id[:8]}.html")
            fig.write_html(output_path, include_plotlyjs="cdn", full_html=True)
            return {"path": output_path}
        except Exception as e:
            return {"error": f"Chart generation failed: {e}"}

    def generate_equity_chart(
        self,
        run_id: str,
        output_path: Optional[str] = None,
        return_base64: bool = False,
    ) -> Dict[str, Any]:
        """Generate equity curve chart as PNG.
        
        Returns:
          - always: {"path": "..."} on success
          - optionally: {"base64": "..."} if return_base64=True
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        equity = result.equity_curves.get("Combined", [])
        dates = result.equity_dates
        if not equity or not dates:
            return {"error": "No equity data available"}
        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=dates, y=equity, mode='lines', name='Equity', line=dict(color='#90caf9', width=2)))
            # Add drawdown on secondary axis
            drawdowns = result.drawdowns.get("Combined", [])
            if drawdowns:
                fig.add_trace(go.Scatter(x=dates, y=[d*100 for d in drawdowns], mode='lines', name='Drawdown %', 
                                        yaxis='y2', line=dict(color='#e57373', width=1)))
            fig.update_layout(
                title=f"Equity Curve - Run {run_id[:8]}",
                template='plotly_dark',
                height=400,
                margin=dict(l=50, r=50, t=60, b=40),
                yaxis=dict(title='Equity'),
                yaxis2=dict(title='Drawdown %', overlaying='y', side='right', showgrid=False),
                legend=dict(orientation='h', yanchor='bottom', y=1.02)
            )
            # Determine output path
            if output_path is None:
                record = self._result_store.get_run(run_id)
                if record and record.artifact_path:
                    out_dir = Path(record.artifact_path)
                else:
                    out_dir = Path.home() / ".local" / "share" / "photontest_gui" / "charts"
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(out_dir / f"equity_{run_id[:8]}.png")
            # Export to PNG
            fig.write_image(output_path, width=1000, height=400, scale=2)
            out = {"path": output_path}
            if return_base64:
                img_bytes = fig.to_image(format="png", width=1000, height=400, scale=2)
                import base64
                out["base64"] = base64.b64encode(img_bytes).decode('utf-8')
            return out
        except Exception as e:
            msg = str(e)
            if "kaleido" in msg.lower() and ("pip install" in msg.lower() or "requires the kaleido" in msg.lower()):
                msg = (
                    "Plotly PNG export requires Kaleido. Install with `pip install --upgrade kaleido` "
                    "or `pip install 'photontest[plot_images]'`."
                )
            return {"error": f"Chart generation failed: {msg}"}

    def generate_html_report(
        self,
        run_id: str,
        output_path: Optional[str] = None,
        include_charts: bool = True,
        return_html: bool = False,
    ) -> Dict[str, Any]:
        """Generate HTML report for a run.
        
        Returns:
          - always: {"path": "..."} on success
          - optionally: {"html": "..."} if return_html=True (truncated for safety)
        """
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        record = self._result_store.get_run(run_id)
        try:
            from photontest.app_services.services.reporting import generate_html_report as gen_html
            html = gen_html(result, record, include_charts=include_charts)
            # Determine output path
            if output_path is None:
                if record and record.artifact_path:
                    out_dir = Path(record.artifact_path)
                else:
                    out_dir = Path.home() / ".local" / "share" / "photontest_gui" / "reports"
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(out_dir / f"report_{run_id[:8]}.html")
            Path(output_path).write_text(html, encoding="utf-8")
            out = {"path": output_path}
            if return_html:
                out["html"] = html[:2000] + "..." if len(html) > 2000 else html
            return out
        except Exception as e:
            return {"error": f"Report generation failed: {e}"}

    def export_metrics_csv(self, run_id: str, output_path: Optional[str] = None) -> Dict[str, Any]:
        """Export metrics to CSV. Returns {path} if successful."""
        if self.config.permissions == "read_only":
            raise PermissionError("Session is read-only")
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.services.reporting import export_metrics_csv as export_csv
            csv_bytes = export_csv(result)
            if output_path is None:
                record = self._result_store.get_run(run_id)
                if record and record.artifact_path:
                    out_dir = Path(record.artifact_path)
                else:
                    out_dir = Path.home() / ".local" / "share" / "photontest_gui" / "exports"
                out_dir.mkdir(parents=True, exist_ok=True)
                output_path = str(out_dir / f"metrics_{run_id[:8]}.csv")
            Path(output_path).write_bytes(csv_bytes)
            return {"path": output_path}
        except Exception as e:
            return {"error": f"CSV export failed: {e}"}

    # --- Convenience: blocking run ---
    def run_backtest_and_wait(
        self,
        portfolio_name: str,
        data_source: str,
        start_date: str,
        end_date: str,
        initial_capital: Optional[float] = None,
        symbols_include: Optional[List[str]] = None,
        symbols_exclude: Optional[List[str]] = None,
        portfolio_config: Optional[PortfolioConfig] = None,
        engine_options: Optional[Dict[str, Any]] = None,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run backtest and block until complete. Returns {run_id, status, metrics, error}."""
        run_id = self.start_run(
            portfolio_name, data_source, start_date, end_date,
            initial_capital, symbols_include, symbols_exclude, portfolio_config,
            engine_options=engine_options,
            idempotency_key=idempotency_key,
        )
        normalization_notes = None
        build_warnings = None
        try:
            for h in reversed(self._history):
                if h.get("action") == "start_run" and h.get("run_id") == run_id:
                    if isinstance(h.get("normalization_notes"), list) and h.get("normalization_notes"):
                        normalization_notes = h.get("normalization_notes")
                    if isinstance(h.get("build_warnings"), list) and h.get("build_warnings"):
                        build_warnings = h.get("build_warnings")
                    break
        except Exception:
            normalization_notes = None
            build_warnings = None
        status = self.wait_for_run(run_id)
        if status["status"] == "completed":
            metrics = self.get_run_metrics(run_id)
            out = {"run_id": run_id, "status": "completed", "metrics": metrics, "error": None}
            result_model = self.get_run_result(run_id)
            if result_model is not None:
                out["entry_signal_matches"] = result_model.entry_signal_matches
            if normalization_notes:
                out["normalization_notes"] = normalization_notes
            if build_warnings:
                out["warnings"] = build_warnings
            return out
        out = {"run_id": run_id, "status": status["status"], "metrics": {}, "error": status.get("error")}
        if normalization_notes:
            out["normalization_notes"] = normalization_notes
        if build_warnings:
            out["warnings"] = build_warnings
        return out

    # --- Analysis tools ---
    def run_rolling_oos_test(self, run_id: str, n_windows: int = 4) -> Dict[str, Any]:
        """Slice a completed run's result into N consecutive windows and analyze consistency.

        Nothing is re-run: each window is cut from the finished equity curve and trades, so
        the parameters are the run's fixed ones. This does NOT re-optimize; for true
        walk-forward OPTIMIZATION (per-window re-fit) use run_walk_forward_optimize. (Honestly relabeled from the misnamed
        ``run_walk_forward``, which stays as a deprecated alias.)"""
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.services.walk_forward import run_walk_forward_analysis
            wf = run_walk_forward_analysis(result, n_windows=n_windows)
            return {
                "n_windows": wf.n_windows,
                "avg_sharpe": wf.avg_sharpe,
                "min_sharpe": wf.min_sharpe,
                "max_sharpe": wf.max_sharpe,
                "consistency_ratio": wf.consistency_ratio,
                "worst_window_return": wf.worst_window_return,
                "best_window_return": wf.best_window_return,
                "degradation_pct": wf.degradation_pct,
                "windows": [{"id": w.window_id, "start": w.start_date, "end": w.end_date,
                            "return_pct": w.return_pct, "sharpe": w.sharpe, "trades": w.n_trades}
                           for w in wf.windows]
            }
        except Exception as e:
            return {"error": f"Walk-forward analysis failed: {e}"}

    # Deprecated alias (honest relabel -> run_rolling_oos_test).
    run_walk_forward = run_rolling_oos_test

    def run_monte_carlo(self, run_id: str, n_simulations: int = 1000, seed: Optional[int] = None,
                        method: str = "bootstrap") -> Dict[str, Any]:
        """Monte Carlo on a completed backtest.

        ``bootstrap`` redraws the run's returns with replacement: how far the end value and the worst drawdown could
        vary. ``shuffle`` reorders its trades: the end value never moves, so only the drawdown is reported."""
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.services.monte_carlo import (
                run_returns_bootstrap_monte_carlo, run_trade_shuffle_monte_carlo,
            )
            simulate = {"bootstrap": run_returns_bootstrap_monte_carlo, "shuffle": run_trade_shuffle_monte_carlo}
            if method not in simulate:
                return {"error": f"method must be bootstrap or shuffle, not {method!r}"}
            initial_capital = (result.portfolio_metrics or {}).get("Initial Capital")
            if initial_capital is None:
                return {"error": f"Run {run_id} has no recorded Initial Capital"}
            mc = simulate[method](
                result, n_simulations=n_simulations, initial_capital=float(initial_capital), seed=seed,
            )
            out = {
                "n_simulations": mc.n_simulations,
                "method": mc.method,
                "original_final": mc.original_final,
                **({} if method == "shuffle" else {
                    "median_final": mc.median_final,
                    "pct_5": mc.pct_5,
                    "pct_95": mc.pct_95,
                    "pct_profitable": mc.pct_profitable,
                    "pct_beat_original": mc.pct_beat_original,
                }),
                "prob_of_ruin": mc.prob_of_ruin,
                "expected_max_dd": mc.expected_max_dd,
                "max_dd_pct_95": mc.max_dd_pct_95,
            }
            from photontest.research.provenance import build_research_provenance
            out["research_provenance"] = build_research_provenance(
                kind="monte_carlo",
                source={"run_id": run_id, "result": result.to_dict()},
                controls={
                    "method": mc.method, "seed": seed,
                    "n_simulations": n_simulations,
                    "deterministic": seed is not None,
                },
                result=out,
            )
            return out
        except Exception as e:
            return {"error": f"Monte Carlo simulation failed: {e}"}

    def run_sensitivity_analysis(self, run_id: str) -> Dict[str, Any]:
        """The older name of ``run_trade_contribution_analysis(run_id=...)``."""
        return self.run_trade_contribution_analysis(run_id=run_id)

    def _run_trade_contribution(self, run_id: str) -> Dict[str, Any]:
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.services.monte_carlo import calculate_sensitivity_analysis
            sa = calculate_sensitivity_analysis(result)
            return {
                "original_pnl": sa.original_pnl,
                "original_sharpe": sa.original_sharpe,
                "original_max_dd": sa.original_max_dd,
                "top_trade_contribution": sa.top_trade_contribution,
                "top_3_contribution": sa.top_3_contribution,
                "top_10_contribution": sa.top_10_contribution,
                "pnl_without_top_1": sa.pnl_without_top_1,
                "pnl_without_top_3": sa.pnl_without_top_3,
                "pnl_without_top_5": sa.pnl_without_top_5,
                "pnl_without_bottom_1": sa.pnl_without_bottom_1,
                "pnl_without_bottom_3": sa.pnl_without_bottom_3,
                "removal_impact": sa.removal_impact[:5],  # Top 5 impacts
            }
        except Exception as e:
            return {"error": f"Trade contribution failed: {e}"}

    def run_regime_analysis(self, run_id: str, benchmark: Optional[str] = None) -> Dict[str, Any]:
        """How the strategy did while a benchmark was rising (bull), falling (bear) or flat (sideways), each day by the benchmark's
        close of the day before.

        ``benchmark`` is a Yahoo symbol such as ``SPY``. Without it the run's own benchmark curve is used.
        """
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.adapters import photontest_adapter
            from photontest.app_services.services.regime_analysis import run_regime_analysis as do_regime

            label = benchmark or next((k for k in result.equity_curves if k.startswith("Benchmark: ")), None)
            if label is None:
                return {"error": "This run has no benchmark prices. Call run_regime_analysis again with "
                                 "benchmark='SPY' (or another Yahoo symbol)."}
            prices = result.equity_curves.get(label)
            if benchmark:
                contract = result.temporal_contract or {}
                found = photontest_adapter.compute_benchmark_equity(
                    benchmark, result.equity_dates, session_labels=result.session_labels,
                    is_intraday=contract.get("is_intraday"), bars_per_session=contract.get("bars_per_session"),
                    session_policy=result.session_policy)
                prices = found.get("equity")
                if not prices:
                    return {"error": f"No benchmark prices for {benchmark}: {found.get('diagnostic')}"}
            ra = do_regime(result, prices)
            # Summarize performance by regime
            perf_summary = []
            for p in ra.performance:
                perf_summary.append({
                    "regime": p.regime.value,
                    "pct_time": p.pct_time,
                    "pnl": p.pnl,
                    "sharpe": p.sharpe,
                    "max_dd": p.max_dd,
                    "trades": p.n_trades,
                    "contribution_pct": p.contribution_pct,
                })
            # Summarize periods
            period_summary = [
                {"regime": p.regime.value, "start": p.start_date, "end": p.end_date, "days": p.days}
                for p in ra.periods[-10:]
            ]
            return {
                "benchmark": label,
                "label_of_a_day": "the benchmark's close of the day before against its 50-day average: 3% above bull, 3% below bear",
                "total_pnl": ra.total_pnl,
                "n_periods": len(ra.periods),
                "performance_by_regime": perf_summary,
                "recent_periods": period_summary,
            }
        except Exception as e:
            return {"error": f"Regime analysis failed: {e}"}

    def run_parameter_sweep(
        self,
        portfolio_name: str,
        data_source: str,
        start_date: str,
        end_date: str,
        param_ranges: Dict[str, List[Any]],
        initial_capital: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run parameter sweep - test multiple parameter combinations.
        
        Uses shared run_spec_builder for consistent behavior with GUI/batch.
        
        Args:
            param_ranges: Dict mapping parameter name to list of values to test
                         (engine options only), e.g. {"fee_model": ["commission"], "commission_rate": [0.0, 5.0]}, in basis points
        Returns:
            {results: [{params: {...}, run_id, status, metrics}, ...], best: {...}}
        """
        from photontest.app_services.services.run_spec_builder import build_sweep_run_specs
        import itertools
        
        # Get portfolio config
        config = self._portfolio_store.get(portfolio_name)
        if config is None:
            return {"error": f"Portfolio not found: {portfolio_name}"}
        
        # Override data/dates (and capital when given) for the sweep; every other saved field stays.
        replacements: Dict[str, Any] = {"data_source": data_source, "start_date": start_date, "end_date": end_date}
        if initial_capital:
            replacements["initial_capital"] = initial_capital
        config_for_sweep = dataclasses.replace(config, **replacements)
        
        # Check combination count
        param_names = list(param_ranges.keys())
        param_values = list(param_ranges.values())
        combinations = list(itertools.product(*param_values))
        if len(combinations) > 50:
            return {"error": f"Too many combinations ({len(combinations)}). Max 50."}
        
        # Build sweep specs using shared builder
        run_specs, warnings, errors = build_sweep_run_specs(
            config_for_sweep, param_ranges, base_tags=["agent_sweep"]
        )
        if errors:
            out = {"error": f"Sweep build error: {errors[0]}"}
            if warnings:
                out["warnings"] = warnings
            return out
        
        results = []
        for spec in run_specs:
            # Extract param values from tags/notes for result
            params = {}
            for pname in param_names:
                params[pname] = spec.engine_options.get(pname)
            
            try:
                events: List[str] = []
                def on_event(e):
                    events.append(str(e))
                record = self._run_manager.start_run(spec, on_event=on_event, mode="backtest")
                run_id = record.run_id
                # Wait for completion
                status = self.wait_for_run(run_id)
                if status["status"] != "completed":
                    results.append({"params": params, "run_id": run_id, "status": status["status"], "error": status.get("error")})
                    continue
                metrics = self.get_run_metrics(run_id)
                results.append({
                    "params": params,
                    "run_id": run_id,
                    "status": status["status"],
                    "sharpe": metrics.get("Sharpe", 0),
                    "return_pct": metrics.get("TotalReturnPct", 0),
                    "max_dd": metrics.get("MaxDD", 0),
                    "trades": metrics.get("Trades", 0),
                })
            except Exception as e:
                results.append({"params": params, "run_id": None, "status": "error", "error": str(e)})
        # Find best by Sharpe
        completed = [r for r in results if r["status"] == "completed"]
        best = max(completed, key=lambda x: x.get("sharpe", 0)) if completed else None
        out = {"results": results, "best": best, "total_runs": len(results)}
        if warnings:
            out["warnings"] = warnings
        return out

    def _load_portfolio_df(
        self,
        config: PortfolioConfig,
        data_source: Optional[str],
        start_date: Optional[str],
        end_date: Optional[str],
    ):
        """Build a RunSpec from the portfolio (with optional data/date overrides) and load the
        MultiIndex OHLCV DataFrame once. Returns (df, error_or_None)."""
        spec, _w, errors = build_run_spec_from_portfolio(
            config,
            data_source_override=data_source,
            start_date_override=start_date,
            end_date_override=end_date,
        )
        if errors:
            return None, f"Run spec error: {errors[0]}"
        try:
            df = load_data(spec, emit_progress=lambda e: None)
        except Exception as e:  # noqa: BLE001 - surface any loader failure as a tool error
            return None, f"Data load failed: {e}"
        if df is None or len(df) == 0:
            return None, "Data load produced no rows for the requested source/dates"
        return df, None

    def run_optimize(
        self,
        portfolio_name: str,
        param_space: Dict[str, List[Any]],
        objective: str = "Sharpe",
        method: str = "grid",
        direction: Optional[str] = None,
        data_source: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        n_iter: int = 50,
        seed: int = 0,
        max_trials: int = 500,
        initial_capital: Optional[float] = None,
        top_n: int = 20,
        capture_returns: bool = False,
        overfit_gate: bool = False,
        param_targets: Optional[Dict[str, str]] = None,
        n_workers: int = 1,
        n_splits: int = 16,
    ) -> Dict[str, Any]:
        """Research-grade in-process parameter optimization (P3-D1).

        Unlike run_parameter_sweep (subprocess RunManager, persisted, capped at 50 combos), this
        reuses ONE shared data cache across every trial and runs the engine in-process — fast enough
        for 100s-1000s of evals. param_space maps Photon engine-option keys to candidate lists (grid)
        or (lo, hi) tuples (random). objective is a preset name or metrics key (e.g. 'car_mdd',
        'Sharpe', 'TotalReturnPct') or the special 'final_equity'. Returns the best config + top-N
        trials + status counts.

        ``overfit_gate=True`` FORCES ``capture_returns`` and attaches an in-sample-only overfitting
        gate block (DSR/PBO/RC/SPA, ``scope="in_sample_only"``) plus an ``optimization_id`` so
        ``run_overfitting_gate`` can recompute the verdict later without re-running the sweep.
        ``n_splits`` is the CSCV split count HONORED by the attached gate (PBO), mirroring
        ``run_overfitting_gate(n_splits=...)`` so the in-line gate is configurable the same way.
        ``n_workers`` is threaded to the optimizer: ``n_workers>1`` evaluates configs across a REAL
        ``ProcessPoolExecutor`` (byte-identical to serial); ``n_workers<=1`` runs the serial loop.

        Cache volatility: the returned ``optimization_id`` resolves through an IN-PROCESS, per-session
        LRU cache (bounded at ``_OPTIMIZE_CACHE_MAX_ENTRIES``). It is NOT durable — it is cleared on
        process restart, is not shared across sessions, and the oldest ids are evicted once the bound
        is hit. Treat an id as ephemeral: consume it (e.g. ``run_overfitting_gate``) within the same
        session/process. A missing/evicted id simply requires re-running the optimization.
        """
        from photontest.research.portfolio_adapter import (
            optimize_portfolio, serialize_optimize_result, validate_param_space,
        )

        config = self._portfolio_store.get(portfolio_name)
        if config is None:
            return {"error": f"Portfolio not found: {portfolio_name}"}
        try:
            validate_param_space(
                param_space, method=method, portfolio_config=config,
                param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"Invalid param_space: {e}"}

        df, err = self._load_portfolio_df(config, data_source, start_date, end_date)
        if err:
            return {"error": err}

        from photontest.research.optimizer import resolve_direction
        direction = resolve_direction(objective, direction)
        obj = _resolve_objective(objective)
        want_returns = bool(capture_returns) or bool(overfit_gate)
        try:
            res = optimize_portfolio(
                config, df, param_space,
                objective=obj, base_engine_options=dict(config.engine_options or {}),
                method=method, direction=direction, n_iter=n_iter, seed=seed,
                max_trials=max_trials, initial_capital=initial_capital,
                capture_returns=want_returns, n_workers=n_workers,
                param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"Optimize failed: {e}"}

        out = serialize_optimize_result(res, top_n=top_n)
        out.update(portfolio=portfolio_name, objective=objective,
                   data_source=data_source or config.data_source)

        # Cache the full OptimizeResult (captured returns included) so run_overfitting_gate can
        # recompute within this process. The id is volatile; only the honest-N trial lineage below
        # is durable across sessions/restarts.
        opt_id = f"opt_{uuid.uuid4().hex[:12]}"
        self._optimize_cache[opt_id] = res
        out["optimization_id"] = opt_id

        # Record this run's trials into the durable TrialRegistry under the semantic experiment key
        # and read back the accumulated cross-session count. This is the honest DSR N: it survives a
        # fresh process/session and dedupes overlapping configs (content-addressed). Falls back to the
        # in-run count if the registry is unavailable (fail-soft; never blocks the gate).
        n_durable = self._record_and_count_trials(
            res, config, param_space, objective, data_source, start_date, end_date)
        # Stamp the durable N onto the cached result so run_overfitting_gate recomputes a verdict with
        # the SAME N this run used (the recompute reads the stamp, not the live registry — keeps the
        # "no re-run, deterministic recompute" contract even if the registry grows afterwards).
        try:
            res.honest_n = int(n_durable)
        except Exception:
            pass
        # Honest cross-session N is the durable TrialRegistry's accumulated count (R1.3).
        out["n_trials_persisted"] = int(n_durable)

        if overfit_gate:
            from photontest.research.overfitting_gate import (
                overfitting_gate_result, serialize_overfit_gate,
            )
            try:
                import warnings as _warnings
                with _warnings.catch_warnings():
                    _warnings.simplefilter("ignore")  # IS-only path warns by design
                    g = overfitting_gate_result(
                        res, n_splits=n_splits,
                        n_trials_override=n_durable,
                    )
                out["overfit"] = serialize_overfit_gate(g)
            except ValueError as e:
                out["overfit_error"] = str(e)
        from photontest.research.provenance import build_research_provenance
        out["research_provenance"] = build_research_provenance(
            kind="optimization",
            source={
                "portfolio": _strategy_identity(config),
                "data_source": data_source or config.data_source,
                "start_date": start_date or config.start_date,
                "end_date": end_date or config.end_date,
            },
            controls={
                "method": method, "seed": seed, "objective": objective,
                "direction": direction, "search_space": param_space,
                "constraints": {"max_trials": max_trials, "n_workers": n_workers},
                "windows": {"start": start_date or config.start_date, "end": end_date or config.end_date},
                "cost_model_identity": dict(config.engine_options or {}),
            },
            candidates=[dict(getattr(t, "config", {}) or {}) for t in res.trials],
            selected=dict(getattr(getattr(res, "best", None), "config", {}) or {}),
            result={k: v for k, v in out.items() if k != "research_provenance"},
        )
        return out

    def _experiment_key(self, config, param_space, objective, data_source, start_date, end_date):
        """The semantic experiment key shared with PhotonDesk's optimizer_service: strategy identity |
        param-space hash | objective | data fingerprint. Returns None if the core registry helpers are
        unavailable so the caller can fail soft."""
        try:
            from photontest.research.trial_registry import (
                registry_key, strategy_hash, param_space_hash, data_fingerprint,
            )
        except ModuleNotFoundError:
            return None
        return registry_key(
            strategy_hash=strategy_hash(_strategy_identity(config)),
            param_space_hash=param_space_hash(param_space),
            objective=str(objective),
            data_fingerprint=data_fingerprint(
                _data_identity(config, data_source, start_date, end_date)),
        )

    def _record_and_count_trials(
        self, res, config, param_space, objective, data_source, start_date, end_date,
    ) -> int:
        """Record every trial config into the durable TrialRegistry under the experiment key and return
        the accumulated DISTINCT-config count (the honest cross-session DSR N). Content-addressed, so
        re-running the same configs is idempotent; a different non-overlapping grid accumulates.

        Fail-soft: any registry error (missing core, locked DB, etc.) falls back to this run's OK-trial
        count so the gate still runs — DSR just loses cross-session memory, never a wrong-by-construction
        verdict."""
        try:
            from photontest.research.trial_registry import strategy_hash
            key = self._experiment_key(
                config, param_space, objective, data_source, start_date, end_date)
            if key is None:
                return self._honest_trial_count(res)
            registry = _open_trial_registry(self.config.trial_registry_path)
            try:
                trials = list(getattr(res, "trials", []) or [])
                config_hashes = [strategy_hash(dict(getattr(t, "config", None) or {})) for t in trials]
                registry.record_trials(key, config_hashes)
                return int(registry.trial_count(key))
            finally:
                registry.close()
        except Exception:
            return self._honest_trial_count(res)

    def _honest_trial_count(self, res) -> int:
        """The N used for DSR. Prefer the durable cross-session count stamped at run_optimize time
        (``res.honest_n``, the TrialRegistry accumulated total, R1.3) so a later run_overfitting_gate
        recompute is deterministic against the run that minted the id. Fall back to this run's OK-trial
        count when no stamp exists (e.g. a WFO result, or the registry was unavailable)."""
        stamped = getattr(res, "honest_n", None)
        if stamped is not None and int(stamped) > 0:
            return int(stamped)
        ok = getattr(res, "ok_trials", None)
        return len(ok) if ok is not None else int(getattr(res, "n_trials", 0))

    def run_overfitting_gate(
        self,
        optimization_id: Optional[str] = None,
        *,
        wfo_id: Optional[str] = None,
        n_splits: int = 16,
        n_boot: int = 1000,
        block_size: float = 10,
        seed: int = 0,
    ) -> Dict[str, Any]:
        """Durable side of the overfitting-gate DUAL API: recompute a verdict from a STORED result.

        Resolve the stored result by ``optimization_id`` (an ``OptimizeResult`` -> in-sample-only
        gate) OR by ``wfo_id`` (a ``WFOResult`` -> the OOS-honest path; the pure fn dispatches on
        type). Returns the serialized gate block + the resolving id, or an error if neither store has
        the id. No re-run: the gate is recomputed from the persisted returns, so it is deterministic.

        Cache volatility: ids resolve through an IN-PROCESS, per-session LRU cache (bounded at
        ``_OPTIMIZE_CACHE_MAX_ENTRIES``), NOT a durable cross-session store — it is cleared on process
        restart and the oldest ids are evicted once the bound is hit. An unknown/evicted id returns an
        error (fail-soft); re-run the optimization to mint a fresh id within this session.
        """
        if not optimization_id and not wfo_id:
            return {"error": "run_overfitting_gate requires optimization_id or wfo_id"}
        key = optimization_id or wfo_id
        res = self._optimize_cache.get(key)
        if res is None:
            kind = "optimization_id" if optimization_id else "wfo_id"
            return {"error": f"unknown {kind} {key!r}"}

        from photontest.research.overfitting_gate import (
            overfitting_gate_result, serialize_overfit_gate,
        )
        try:
            import warnings as _warnings
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")  # IS-only path warns by design
                g = overfitting_gate_result(
                    res, n_splits=n_splits, n_boot=n_boot, block_size=block_size, seed=seed,
                    n_trials_override=self._honest_trial_count(res),
                )
        except ValueError as e:
            return {"error": f"Overfitting gate failed: {e}"}
        out = serialize_overfit_gate(g)
        out[("optimization_id" if optimization_id else "wfo_id")] = key
        return out

    def _resolve_optimize_result(self, optimization_id: Optional[str]):
        """Resolve a STORED OptimizeResult by id (same resolver shape as run_overfitting_gate).

        Returns (res, None) on hit or (None, error_dict) on a missing/blank id, so callers can
        forward the error verbatim (`{"error": ...}`)."""
        if not optimization_id:
            return None, {"error": "optimization_id required"}
        res = self._optimize_cache.get(optimization_id)
        if res is None:
            return None, {"error": f"unknown optimization_id {optimization_id!r}"}
        return res, None

    def compute_sensitivity_surface(
        self,
        optimization_id: Optional[str] = None,
        *,
        axes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Objective-over-grid surface from a STORED OptimizeResult's trials (Task 8c).

        Each OK trial becomes ``{"params": trial.config, "objective": trial.objective}`` so the
        agent/Desk can see how the objective moves across the param space (a flat plateau = robust,
        a lone spike = fragile). ``axes`` defaults to the union of varied param keys across trials.
        This thin extraction over ``result.trials`` is the SHIM; when the PhotonDesk core surface
        helper lands it replaces the body with no MCP-surface change (same payload keys)."""
        res, err = self._resolve_optimize_result(optimization_id)
        if err is not None:
            return err

        trials = [t for t in getattr(res, "trials", []) if t.status == "ok" and t.objective is not None]
        surface = [
            {"params": dict(t.config), "objective": float(t.objective)}
            for t in trials
        ]
        if axes is None:
            seen: List[str] = []
            for t in trials:
                for k in t.config:
                    if k not in seen:
                        seen.append(k)
            axes = seen
        else:
            axes = list(axes)
        return {
            "optimization_id": optimization_id,
            "axes": axes,
            "surface": surface,
            "n_points": len(surface),
            "direction": getattr(res, "direction", "max"),
        }

    def run_trade_contribution_analysis(
        self,
        optimization_id: Optional[str] = None,
        *,
        top_k: int = 5,
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """How much of a result rests on a few lucky trades. Give ``run_id`` or ``optimization_id``.

        ``run_id``: a finished run's P&L without its best and worst trades.
        ``optimization_id``: on the STORED OptimizeResult's best trial, drop the ``top_k``
        largest positive per-period contributors from the best trial's captured returns and
        re-measure the objective (per-period Sharpe), to detect a result carried by a handful of
        lucky periods. ``fragile`` when the objective collapses past a threshold. This per-period
        proxy is the SHIM; delegate to the PhotonDesk core trade-contribution helper when it lands."""
        import numpy as np
        from photontest.metrics.overfitting import _per_period_sharpe

        if bool(run_id) == bool(optimization_id):
            return {"error": "Give either run_id (a finished run) or optimization_id (from run_optimize)."}
        if run_id:
            return self._run_trade_contribution(run_id)
        res, err = self._resolve_optimize_result(optimization_id)
        if err is not None:
            return err

        best = getattr(res, "best", None)
        returns = getattr(best, "returns", None) if best is not None else None
        if not returns:
            return {"error": "no captured returns on best trial (run_optimize with capture_returns=True)"}

        k = max(0, int(top_k))
        arr = np.asarray(returns, dtype=np.float64)
        obj_full = _per_period_sharpe(arr)
        if obj_full is None:
            return {"error": "objective undefined on captured returns (constant/too-short series)"}

        # Drop the top_k LARGEST positive contributors (lucky periods); recompute the objective.
        order = np.argsort(arr)[::-1]
        drop = set(int(i) for i in order[:k] if arr[int(i)] > 0.0)
        kept = np.asarray([arr[i] for i in range(arr.size) if i not in drop], dtype=np.float64)
        obj_ex = _per_period_sharpe(kept) if kept.size >= 2 else None

        obj_full_f = float(obj_full)
        obj_ex_f = float(obj_ex) if obj_ex is not None else None
        # Fragile when the lucky periods carry most of the edge: ex-top-k collapses to <= half the
        # full objective (or below zero / undefined). Mirrors the lucky-trade intuition.
        fragile = (
            obj_ex_f is None
            or obj_ex_f <= 0.0
            or (obj_full_f > 0.0 and obj_ex_f <= 0.5 * obj_full_f)
        )
        return {
            "optimization_id": optimization_id,
            "top_k": int(min(k, len(drop))),
            "objective_full": obj_full_f,
            "objective_ex_top_k": obj_ex_f,
            "n_periods": int(arr.size),
            "fragile": bool(fragile),
        }

    def run_cv_optimize(
        self,
        portfolio_name: str,
        param_space: Dict[str, List[Any]],
        objective: str = "Sharpe",
        method: str = "grid",
        direction: Optional[str] = None,
        n_splits: int = 4,
        embargo_frac: float = 0.0,
        agg: str = "mean",
        data_source: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        n_iter: int = 50,
        seed: int = 0,
        max_trials: int = 500,
        initial_capital: Optional[float] = None,
        top_n: int = 20,
        capture_candidate_returns: bool = False,
        param_targets: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Research-grade in-process CROSS-VALIDATED optimization (P3-D5).

        Score each config by the AGGREGATE (mean/median) of its objective across K purged+embargoed
        OOS folds, so the winner is robust ACROSS periods rather than fit to a single window. Returns
        the cross-validated winner + top-N configs by CV score + per-config fold scores.
        ``param_targets`` (key -> ``"engine_option"`` | ``"strategy_var"``) overrides the
        prefix-derived routing so a bare/ambiguous key can optimize a strategy variable (mirrors
        ``run_optimize``).

        ``capture_candidate_returns`` (R1.2b, opt-in, default off): when True, each scored config
        retains its per-fold OOS return SERIES so the overfit gate can build the candidate matrix and
        emit honest RC/SPA/PBO. The captured ``CVOptimizeResult`` is stored under the returned
        ``cv_id`` (same IN-PROCESS per-session LRU cache as ``wfo_id``) so a downstream gate can
        consume it; off keeps the standard path unchanged (the gate reports those stats as
        unavailable)."""
        from photontest.research.portfolio_adapter import (
            cross_validated_optimize_portfolio, serialize_cv_result, validate_param_space,
        )

        config = self._portfolio_store.get(portfolio_name)
        if config is None:
            return {"error": f"Portfolio not found: {portfolio_name}"}
        try:
            validate_param_space(
                param_space, method=method, portfolio_config=config,
                param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"Invalid param_space: {e}"}

        df, err = self._load_portfolio_df(config, data_source, start_date, end_date)
        if err:
            return {"error": err}

        from photontest.research.optimizer import resolve_direction
        direction = resolve_direction(objective, direction)
        obj = _resolve_objective(objective)
        try:
            res = cross_validated_optimize_portfolio(
                config, df, param_space,
                objective=obj, base_engine_options=dict(config.engine_options or {}),
                method=method, direction=direction, n_splits=n_splits,
                embargo_frac=embargo_frac, agg=agg, n_iter=n_iter, seed=seed,
                max_trials=max_trials, initial_capital=initial_capital,
                capture_candidate_returns=capture_candidate_returns,
                param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"CV optimize failed: {e}"}

        out = serialize_cv_result(res, top_n=top_n)
        out.update(portfolio=portfolio_name, objective=objective,
                   data_source=data_source or config.data_source)
        # Persist the CVOptimizeResult under a durable cv_id (mirrors run_walk_forward_optimize's
        # wfo_id) so a downstream overfit gate can consume the captured per-fold OOS matrix from the
        # STORED result; without a producer storing it the candidate matrix would be unreachable.
        cv_id = f"cv_{uuid.uuid4().hex[:12]}"
        self._optimize_cache[cv_id] = res
        out["cv_id"] = cv_id
        return out

    def run_walk_forward_optimize(
        self,
        portfolio_name: str,
        param_space: Dict[str, List[Any]],
        objective: str = "Sharpe",
        method: str = "grid",
        direction: Optional[str] = None,
        n_windows: int = 3,
        anchored: bool = True,
        warmup_bars: int = 60,  # bars traded before each OOS window (mirrors research DEFAULT_WFO_WARMUP_BARS)
        data_source: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        n_iter: int = 50,
        seed: int = 0,
        max_trials: int = 500,
        initial_capital: Optional[float] = None,
        capture_candidate_oos: bool = False,
        param_targets: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Research-grade in-process TRUE walk-forward optimization (P3-D2).

        For each OOS window: optimize param_space on the in-sample history, freeze the winner, run it
        forward on the out-of-sample window (trading from ``warmup_bars`` before it), and score only the
        within-window OOS bars. Indicators read all earlier bars.
        Windows are independent diagnostics: holdings, cash, orders and switching costs do not
        carry between winners. Non-overlapping windows return a hypothetical independent-window
        index; overlapping windows retain all per-window evidence without an aggregate curve.
        Returns per-window winners/status, parameter history and descriptive window summaries.
        ``param_targets`` (key ->
        ``"engine_option"`` | ``"strategy_var"``) overrides the prefix-derived routing so a
        bare/ambiguous key can optimize a strategy variable (mirrors ``run_optimize``).

        ``capture_candidate_oos`` (R1.2b, opt-in, default off): when True, the candidate x period OOS
        matrix is captured onto the stored ``WFOResult`` so ``run_overfitting_gate(wfo_id=...)`` emits
        honest RC/SPA/PBO (and the R1.2 DSR) over the REAL candidate set; off keeps the standard path
        unchanged and the gate reports those stats as unavailable (explicit), not silently absent.

        Cache volatility: the returned ``wfo_id`` resolves through an IN-PROCESS, per-session LRU
        cache (bounded at ``_OPTIMIZE_CACHE_MAX_ENTRIES``). It is NOT durable — cleared on process
        restart, not shared across sessions, and oldest ids are evicted once the bound is hit. Consume
        the id (e.g. ``run_overfitting_gate(wfo_id=...)``) within the same session/process; a
        missing/evicted id simply requires re-running the walk-forward optimization."""
        from photontest.research.portfolio_adapter import (
            serialize_wfo_result, validate_param_space, walk_forward_optimize_portfolio,
        )

        config = self._portfolio_store.get(portfolio_name)
        if config is None:
            return {"error": f"Portfolio not found: {portfolio_name}"}
        try:
            validate_param_space(
                param_space, method=method, portfolio_config=config,
                param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"Invalid param_space: {e}"}

        df, err = self._load_portfolio_df(config, data_source, start_date, end_date)
        if err:
            return {"error": err}

        from photontest.research.optimizer import resolve_direction
        direction = resolve_direction(objective, direction)
        obj = _resolve_objective(objective)
        try:
            res = walk_forward_optimize_portfolio(
                config, df, param_space,
                objective=obj, base_engine_options=dict(config.engine_options or {}),
                method=method, direction=direction, n_windows=n_windows, anchored=anchored,
                warmup_bars=warmup_bars, n_iter=n_iter, seed=seed, max_trials=max_trials,
                initial_capital=initial_capital,
                capture_candidate_oos=capture_candidate_oos, param_targets=param_targets,
            )
        except ValueError as e:
            return {"error": f"Walk-forward optimize failed: {e}"}

        out = serialize_wfo_result(res)
        out.update(portfolio=portfolio_name, objective=objective,
                   data_source=data_source or config.data_source)
        # Persist the WFOResult under a durable wfo_id so run_overfitting_gate(wfo_id=...) — the OOS
        # side of the DUAL API — can recompute the OOS-honest verdict from the STORED result (the
        # WFOResult dispatches to overfitting_gate_wfo automatically). Without a producer storing the
        # result, the wfo_id branch is unreachable.
        wfo_id = f"wfo_{uuid.uuid4().hex[:12]}"
        self._optimize_cache[wfo_id] = res
        out["wfo_id"] = wfo_id
        from photontest.research.provenance import build_research_provenance
        out["research_provenance"] = build_research_provenance(
            kind="walk_forward_optimization",
            source={
                "portfolio": _strategy_identity(config),
                "data_source": data_source or config.data_source,
                "start_date": start_date or config.start_date,
                "end_date": end_date or config.end_date,
            },
            controls={
                "method": method, "seed": seed, "objective": objective,
                "direction": direction, "search_space": param_space,
                "constraints": {"max_trials": max_trials},
                "windows": {
                    "n_windows": n_windows, "anchored": anchored,
                    "warmup_bars": warmup_bars,
                },
                "cost_model_identity": dict(config.engine_options or {}),
            },
            candidates=getattr(res, "param_history", None),
            selected=getattr(res, "param_history", None),
            result={k: v for k, v in out.items() if k != "research_provenance"},
        )
        return out

    def generate_notebook_snippet(self, run_id: str) -> Dict[str, Any]:
        """Generate Python code snippet for analyzing a run in a Jupyter notebook."""
        result = self.get_run_result(run_id)
        if not result:
            return {"error": f"Run {run_id} not found or incomplete"}
        try:
            from photontest.app_services.services.notebook_export import generate_run_snippet
            snippet = generate_run_snippet(run_id, result)
            return {"snippet": snippet, "run_id": run_id}
        except Exception as e:
            return {"error": f"Notebook export failed: {e}"}

    def analyze_trade_patterns(self, run_id: str) -> Dict[str, Any]:
        """Analyze trade patterns (weekday and month of entry, streaks, holding periods)."""
        result = self.get_run_result(run_id)
        if not result or not result.trades:
            return {"error": f"Run {run_id} not found or has no trades"}
        try:
            from photontest.app_services.services.trade_patterns import run_pattern_analysis
            analysis = run_pattern_analysis(result.trades, result.equity_dates)
            # Time patterns
            time_summary = {}
            for key, tp in analysis.time_patterns.items():
                time_summary[key] = {
                    "best": tp.best_period,
                    "worst": tp.worst_period,
                    "values": tp.values,
                }
            return {
                "total_trades": analysis.total_trades,
                "time_patterns": time_summary,
                "streaks": {
                    "max_wins": analysis.streak_pattern.max_win_streak,
                    "max_losses": analysis.streak_pattern.max_loss_streak,
                    "current": analysis.streak_pattern.current_streak,
                    "avg_win_streak": analysis.streak_pattern.avg_win_streak,
                    "avg_loss_streak": analysis.streak_pattern.avg_loss_streak,
                },
                "holding": {
                    "avg_bars_winners": analysis.holding_pattern.avg_hold_winners,
                    "avg_bars_losers": analysis.holding_pattern.avg_hold_losers,
                    "optimal_range": analysis.holding_pattern.optimal_hold_range,
                },
                "insights": analysis.insights[:5],  # Top 5 insights
            }
        except Exception as e:
            return {"error": f"Pattern analysis failed: {e}"}

    # --- Session persistence ---
    def to_dict(self) -> Dict[str, Any]:
        """Serialize session for persistence."""
        return {
            "session_id": self.session_id,
            "created_at": self._created_at,
            "config": {
                "timeout_seconds": self.config.timeout_seconds,
                "permissions": self.config.permissions,
                "live_mutations_enabled": self.config.live_mutations_enabled,
                "use_portfolio_config": self.config.use_portfolio_config,
                "poll_interval": self.config.poll_interval,
                "idempotency_scope": self.config.idempotency_scope,
                "trial_registry_path": (
                    None
                    if self.config.trial_registry_path is None
                    else str(self.config.trial_registry_path)
                ),
                "data_roots": (
                    None
                    if self.config.data_roots is None
                    else [str(root) for root in self.config.data_roots]
                ),
            },
            "history": self._history,
        }

    def save(self, path: Optional[Path] = None) -> Path:
        """Save session to disk."""
        if path is None:
            sessions_dir = Path.home() / ".photontest_gui" / "agent_sessions"
            sessions_dir.mkdir(parents=True, exist_ok=True)
            path = sessions_dir / f"{self.session_id}.json"
        text = json.dumps(self.to_dict(), indent=2)
        Path(path).write_text(text)
        return path

    @classmethod
    def load(cls, path: Path) -> "AgentSession":
        """Load session from disk."""
        with open(path) as f:
            data = json.load(f)
        saved = data["config"]
        data_roots = saved.get("data_roots")
        config = AgentSessionConfig(
            session_id=data["session_id"],
            timeout_seconds=saved.get("timeout_seconds", 300),
            poll_interval=saved.get("poll_interval", AgentSessionConfig.poll_interval),
            permissions=saved.get("permissions", "write_safe"),
            live_mutations_enabled=saved.get("live_mutations_enabled", False),
            use_portfolio_config=saved.get("use_portfolio_config", True),
            idempotency_scope=saved.get("idempotency_scope"),
            trial_registry_path=saved.get("trial_registry_path"),
            data_roots=None if data_roots is None else tuple(data_roots),
        )
        session = cls(config)
        session._created_at = data.get("created_at", session._created_at)
        session._history = data.get("history", [])
        return session
