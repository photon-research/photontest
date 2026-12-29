"""One symbol's candles for the trade chart, from the data a run read: an ordinary run's config or a script run's script."""

from __future__ import annotations

from pathlib import Path
import warnings

import pandas as pd

# Column-name candidates for both naming conventions seen in the engine.
_COL_MAP: dict[str, tuple[str, ...]] = {
    "open": ("O", "open", "Open"),
    "high": ("H", "high", "High"),
    "low": ("L", "low", "Low"),
    "close": ("C", "close", "Close"),
    "volume": ("V", "volume", "Volume"),
}


def _import_adapter():
    """Import the photontest adapter bits we need. Raises ImportError if absent."""
    from photontest.app_services.adapters.photontest_adapter import load_data
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE

    return load_data, PortfolioConfig, RunSpec, DEFAULT_ENGINE


def _pick(columns, candidates: tuple[str, ...]) -> str | None:
    cols = {str(c): c for c in columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    return None


def _require_file(path: Path) -> None:
    if not path.exists():
        raise ValueError(f"The run's price file is gone: {path}. Put it back or run the test again.")


def price_file_changed(used: dict) -> bool:
    """Whether the local price file a run read was written again since; a ValueError when it is gone."""
    if used.get("size") is None:  # not a local file
        return False
    path = Path(used["source"])
    _require_file(path)
    stat = path.stat()
    return (stat.st_size, pd.Timestamp(stat.st_mtime, unit="s", tz="UTC").isoformat()) != (used["size"], used["mtime"])


def same_prices(used: dict, again: dict) -> bool:
    """Whether two reads saw the same prices; how the file was named (the script, default data, --data) does not matter."""
    return {**used, "origin": None} == {**again, "origin": None}


def script_inputs(run, source_text: str, origin_path: str) -> dict:
    """What ``load_script_panel`` and a rerun need to read the bars a script run read, or a ValueError that says why
    those bars cannot be read again."""
    from photontest.rts_variants import _snapshot, _source_hash

    rts = run.rts or {}
    used = rts.get("data_used") or {}
    if not used.get("source") or not origin_path:
        raise ValueError("This run did not keep which prices it read. Run the script again to see its chart.")
    files = _snapshot(origin_path, source_text, rts.get("bindings"))[3]
    saved = rts.get("resolved_source_sha256")
    if (_source_hash(files) != saved) if saved else len(files) != 1:
        raise ValueError("A file the script includes may have changed after this run. Run the script again.")
    default = used["source"] if str(used.get("origin")).startswith("default") else None
    return {"source_text": source_text, "data": rts.get("data") or default, "file_bindings": rts.get("bindings"),
            "engine_options": rts.get("engine_options")}


def _script_panel(run, source_text: str, origin_path: str, start: str | None, end: str | None) -> pd.DataFrame:
    from photontest.research.book_stream import load_script_panel

    return load_script_panel(origin_path, start=start, end=end, **script_inputs(run, source_text, origin_path))


def _config_panel(config: dict, data_source: str | None, start: str | None, end: str | None) -> pd.DataFrame:
    """The bars of an ordinary run: mirrors RunManager._run_core's spec, so they are what the backtest saw."""
    load_data, PortfolioConfig, RunSpec, DEFAULT_ENGINE = _import_adapter()

    config = dict(config)
    if data_source:
        config.setdefault("data_source", data_source)
    pc = PortfolioConfig.from_dict(config)
    if Path(str(pc.data_source)).is_absolute():
        _require_file(Path(pc.data_source))
    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
    data_provenance, _provenance_warnings = check_portfolio_data_provenance(pc)
    for message in _provenance_warnings:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    engine_options = dict(config.get("engine_options", {}))
    engine_options["use_portfolio_config"] = True
    engine_options["portfolio_config_json"] = pc.to_json()
    engine_options.setdefault("engine", DEFAULT_ENGINE)
    benchmark = config.get("benchmark_source")
    if benchmark:
        engine_options["benchmark_source"] = benchmark
    return load_data(RunSpec(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=start or pc.start_date,
        end_date=end or pc.end_date,
        initial_capital=pc.initial_capital,
        engine_options=engine_options,
        data_provenance=data_provenance,
    ))


def load_run_panel(run, start: str | None = None, end: str | None = None, *, source_text: str | None = None,
                   origin_path: str | None = None) -> pd.DataFrame:
    """Every bar of the data the run read. ``source_text`` and ``origin_path`` are a script run's own text and file."""
    if run.portfolio_config:
        return _config_panel(run.portfolio_config, run.data_source, start, end)
    if run.kind == "rts_test":
        return _script_panel(run, source_text or "", origin_path or "", start, end)
    raise ValueError("This run has no prices to draw")


def load_run_bars(run, symbol: str, start: str | None = None, end: str | None = None, *,
                  source_text: str | None = None, origin_path: str | None = None) -> tuple[list[dict], str | None]:
    """One symbol's daily candles ``{time: 'YYYY-MM-DD', open, high, low, close, volume}`` from the data the run read,
    and a note when a script run's prices are not surely the ones it read.

    ``source_text`` and ``origin_path`` are a script run's own text and file. [] when the symbol has no bars there.
    """
    used = (run.rts or {}).get("data_used") or {}
    note = None
    if run.kind == "rts_test" and price_file_changed(used):
        note = "The price file changed after this run. The chart shows the file as it is now."
    elif run.kind == "rts_test" and used.get("size") is None:
        note = f"Read again from {used.get('source')}. Prices updated after this run may differ."
    if simulated := ((used.get("simulated") or {}).get("symbols") or {}).get(symbol):
        note = f"{symbol} is simulated history through {simulated['last']}. " + (note or "")
    panel = load_run_panel(run, start, end, source_text=source_text, origin_path=origin_path)
    bars = [] if panel is None or panel.empty else _candles(panel, symbol, start, end)
    if note is None:
        return bars, None
    dates, shown = (run.equity_series or {}).get("dates") or [], {bar["time"] for bar in bars}
    traded = {str(dates[int(trade[key])])[:10] for trade in run.trades or [] if trade.get("symbol") == symbol
              for key in ("entry_date_idx", "exit_date_idx") if key in trade}
    if not bars or any((not start or day >= start) and (not end or day <= end) for day in traded - shown):
        raise ValueError(f"The prices changed after this run and no longer have {symbol} on these dates: "
                         f"{used['source']}. Run the script again.")
    return bars, note


def _candles(panel: pd.DataFrame, symbol: str, start: str | None, end: str | None) -> list[dict]:
    if symbol not in panel.index.get_level_values("symbol"):
        return []
    bars = panel.xs(symbol, level="symbol").sort_index()
    columns = {name: _pick(bars.columns, candidates) for name, candidates in _COL_MAP.items()}
    if not all(columns[name] for name in ("open", "high", "low", "close")):
        return []
    frame = pd.DataFrame({name: pd.to_numeric(bars[column], errors="coerce") if column else 0.0
                          for name, column in columns.items()})
    frame = frame.dropna(subset=["open", "high", "low", "close"]).fillna({"volume": 0.0})
    # The chart has one candle a day: an intraday run's bars make up their day's candle.
    days = frame.groupby(pd.DatetimeIndex(frame.index).strftime("%Y-%m-%d")).agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return [{"time": day, **row} for day, row in days.astype(float).to_dict("index").items()
            if (not start or day >= start) and (not end or day <= end)]
