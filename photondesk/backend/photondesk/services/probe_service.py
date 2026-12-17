"""Signal-probe service -- entry-signal match-rate before a full backtest (X25).

Reconstructs the engine RunSpec from a session's portfolio_config (mirroring
RunManager._run_core / bars_service), calls the photontest adapter's load_data,
builds each strategy, and calls the adapter helper
``probe_entry_signal_matches(strategy, data, max_dates, engine_options=...)`` to count how often the
entry signal fires. This is the real backend behind the one-click "Probe" button
and the agent's ``probe_signals`` tool (the old agent path called a non-existent
``ExpressionValidator.probe_signal`` -- this replaces it).

An optional ``expression`` overrides the entry condition of the FIRST strategy
(used by the agent tool, which probes a single expression). When omitted, every
strategy in the config is probed against its own ``entry_setup``.

Returns a dict:
    {
      "data_source": str,
      "max_dates": int,            # sampling cap actually applied
      "strategies": [
        {
          "name": str,
          "entry_setup": str,
          "total_bars": int,
          "entry_matches": int,
          "match_rate": float,     # entry_matches / total_bars (0.0 when no bars)
          "symbols_with_matches": int,
          "total_symbols": int,
          "sampled": bool,
          "error": str | None,     # per-strategy probe error (compile failure etc.)
        },
        ...
      ],
      "error": str | None,         # top-level error (no data / photontest missing)
    }
"""

from __future__ import annotations


def _import_adapter():
    """Import the photontest adapter bits we need. Raises ImportError if absent."""
    from photontest.app_services.adapters.photontest_adapter import (
        load_data,
        load_timeframe_sources,
        build_strategy_from_config,
        probe_entry_signal_matches,
    )
    from photontest.app_services.domain.portfolio_config import PortfolioConfig
    from photontest.app_services.domain.models import RunSpec
    from photontest.app_services.services.engine_options_schema import DEFAULT_ENGINE

    return (
        load_data,
        load_timeframe_sources,
        build_strategy_from_config,
        probe_entry_signal_matches,
        PortfolioConfig,
        RunSpec,
        DEFAULT_ENGINE,
    )


def probe_session_signals(
    portfolio_config: dict,
    data_source: str | None = None,
    expression: str | None = None,
    max_dates: int = 1500,
) -> dict:
    """Probe entry-signal match counts for a session's strategies.

    Mirrors RunManager._run_core spec construction so we load exactly the data a
    backtest would see, then probes each strategy's compiled entry signal on a
    (sampled) slice. ``expression`` overrides the first strategy's ``entry_setup``.
    """
    if not portfolio_config:
        return {"data_source": data_source or "", "max_dates": max_dates,
                "strategies": [], "error": "No portfolio config"}

    try:
        (
            load_data,
            load_timeframe_sources,
            build_strategy_from_config,
            probe_entry_signal_matches,
            PortfolioConfig,
            RunSpec,
            DEFAULT_ENGINE,
        ) = _import_adapter()
    except ImportError:
        return {
            "data_source": data_source or portfolio_config.get("data_source", ""),
            "max_dates": max_dates,
            "strategies": [],
            "error": "Signal probing requires photontest to be installed",
        }

    config = dict(portfolio_config)
    if data_source:
        config["data_source"] = data_source

    try:
        pc = PortfolioConfig.from_dict(config)
    except Exception as e:  # noqa: BLE001 -- surface a clean message to the UI
        return {
            "data_source": config.get("data_source", ""),
            "max_dates": max_dates,
            "strategies": [],
            "error": f"Invalid portfolio config: {e}",
        }

    if not pc.strategies:
        return {
            "data_source": pc.data_source,
            "max_dates": max_dates,
            "strategies": [],
            "error": "Portfolio config has no strategies to probe",
        }

    from photontest.app_services.services.run_spec_builder import check_portfolio_data_provenance
    data_provenance, provenance_warnings = check_portfolio_data_provenance(pc)

    # --- mirror RunManager._run_core spec construction ---
    engine_options = dict(config.get("engine_options", {}))
    engine_options["use_portfolio_config"] = True
    engine_options["portfolio_config_json"] = pc.to_json()
    engine_options.setdefault("engine", DEFAULT_ENGINE)
    benchmark = config.get("benchmark_source")
    if benchmark:
        engine_options["benchmark_source"] = benchmark

    spec = RunSpec(
        portfolio_name=pc.name,
        data_source=pc.data_source,
        start_date=pc.start_date,
        end_date=pc.end_date,
        initial_capital=pc.initial_capital,
        engine_options=engine_options,
        data_provenance=data_provenance,
    )

    try:
        data = load_data(spec)
        timeframe_sources = load_timeframe_sources(spec)
    except Exception as e:  # noqa: BLE001
        return {
            "data_source": pc.data_source,
            "max_dates": max_dates,
            "strategies": [],
            "error": f"Failed to load data: {e}",
        }
    if data is None or getattr(data, "empty", True):
        return {
            "data_source": pc.data_source,
            "max_dates": max_dates,
            "strategies": [],
            "error": "No data loaded for the configured data source / date range",
        }

    results: list[dict] = []
    for i, strat_cfg in enumerate(pc.strategies):
        entry_setup = strat_cfg.entry_setup
        # The agent probes a single expression -> override the first strategy.
        if expression and i == 0:
            entry_setup = expression
            strat_cfg.entry_setup = expression
        try:
            strategy = build_strategy_from_config(
                strat_cfg,
                portfolio_config=pc,
            )
            probe_options = dict(engine_options)
            if timeframe_sources:
                probe_options["tf_data"] = timeframe_sources
            if getattr(pc, "library", None):
                library = dict(pc.library)
                library.update(dict(probe_options.get("library") or {}))
                probe_options["library"] = library
            if getattr(pc, "data_definitions", None):
                data_definitions = dict(pc.data_definitions)
                data_definitions.update(
                    dict(probe_options.get("data_definitions") or {})
                )
                probe_options["data_definitions"] = data_definitions
            if getattr(pc, "sessions", None):
                sessions = dict(pc.sessions)
                sessions.update(dict(probe_options.get("sessions") or {}))
                probe_options["sessions"] = sessions
            probe = probe_entry_signal_matches(
                strategy,
                data,
                max_dates=max_dates,
                engine_options=probe_options,
            )
        except Exception as e:  # noqa: BLE001
            results.append({
                "name": strat_cfg.name,
                "entry_setup": entry_setup,
                "total_bars": 0,
                "entry_matches": 0,
                "match_rate": 0.0,
                "symbols_with_matches": 0,
                "total_symbols": 0,
                "sampled": bool(max_dates),
                "error": str(e),
            })
            # Only the first strategy carries the override; once probed, stop.
            if expression:
                break
            continue

        results.append({
            "name": strat_cfg.name,
            "entry_setup": entry_setup,
            "total_bars": int(probe.get("total_bars", 0)),
            "entry_matches": int(probe.get("entry_matches", 0)),
            "match_rate": float(probe.get("match_rate", 0.0)),
            "symbols_with_matches": int(probe.get("symbols_with_matches", 0)),
            "total_symbols": int(probe.get("total_symbols", 0)),
            "sampled": bool(probe.get("sampled", bool(max_dates))),
            "error": probe.get("error"),
        })
        # The agent path probes exactly one expression against strategy[0].
        if expression:
            break

    return {
        "data_source": pc.data_source,
        "max_dates": max_dates,
        "strategies": results,
        "data_provenance": data_provenance,
        "data_provenance_warnings": provenance_warnings,
        "error": None,
    }
