"""Static futures input facts; all financial transitions are owned by Rust."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from photontest.engine.rust.dispatch import RustUnsupported


def frame_input(source: Any) -> tuple[Any, dict[str, str]]:
    """Expose a prebuilt cache's matrices on the usual (date, symbol) frame boundary.

    The frame is dense, as the cache is, and its columns are the cache's own values. The frame path stores OHLCV and
    ordinary extras as float32 like ``SharedDataCache.from_df``; the second value names the float64 cache matrices
    whose values float32 does not keep exactly (with their dtype): ``columnar`` keeps those in float64, and
    ``spec.run`` admits them only for formulas [PY] computes in float64 (``_refuse_float64_cache_reads``).
    Categorical extras get their labels back, so they meet the frame path's own refusal.
    """
    from photontest.shared_cache import SharedDataCache

    if not isinstance(source, SharedDataCache):
        return source, {}
    from photontest.engine.run import _base_matrices_from_cache
    from photontest.futures_identity import ROLL_COST_METADATA_KEYS
    from photontest.realtest_normalize import FLOAT64_METADATA_COLUMNS

    matrices = _base_matrices_from_cache(source)  # also restores/validates categorical event identities
    metadata = dict(source.build_metadata or {})
    categorical = metadata.get("categorical_columns") or {}
    columns, inexact = {}, {}
    for name, value in matrices.items():
        if name in ROLL_COST_METADATA_KEYS:
            continue
        if not isinstance(value, np.ndarray) or value.shape != source.C.shape:
            raise RustUnsupported(f"cache matrix {name!r} is not a date x symbol array")
        if name in categorical and name != "futures_roll_event_id":
            codes = np.asarray(value, dtype=np.float64)
            labels = np.asarray(categorical[name]["labels"], dtype=object)
            restored = np.full(codes.shape, np.nan, dtype=object)
            selected = np.isfinite(codes)
            restored[selected] = labels[codes[selected].astype(np.int64) - 1]
            value = restored
        elif (value.dtype != np.float32 and name != "futures_roll_event_id" and name != "futures_roll_cost"
              and str(name).lower() not in FLOAT64_METADATA_COLUMNS):
            wide = np.asarray(value, dtype=np.float64)
            if not np.array_equal(wide.astype(np.float32).astype(np.float64), wide, equal_nan=True):
                if value.dtype != np.float64:
                    raise RustUnsupported(f"cache matrix {name!r} holds {value.dtype} values that float32 does not "
                                          "keep exactly")
                inexact[str(name)] = str(value.dtype)
        columns[name] = value.ravel()
    index = pd.MultiIndex.from_product([source.all_dates, source.symbols], names=["date", "symbol"])
    frame = pd.DataFrame(columns, index=index)
    # A cache has no attrs: Python reads its timeframe and session facts from build_metadata, never source_symbols.
    frame.attrs.update({key: value for key, value in metadata.items() if key != "source_symbols"})
    frame.attrs.update({name: matrices[name] for name in ROLL_COST_METADATA_KEYS if name in matrices})
    return frame, inexact


def instrument_options(options: Mapping[str, Any], symbols: list[str]) -> dict[str, Any]:
    """Resolve imported symbol names and homogeneous multipliers as run.py:2281-2314."""
    result = dict(options)
    if not (result.get("realtest_data_bindings") or {}).get("economics"):
        return result
    from photontest.realtest_execution import normalize_csv_symbol

    metadata = {normalize_csv_symbol(symbol): facts for symbol, facts in
                dict(result.get("instrument_metadata_by_symbol") or {}).items()}
    values = {float(metadata.get(normalize_csv_symbol(symbol), {}).get("point_value", 1))
              for symbol in symbols}
    explicit = result.get("point_value", result.get("PointValue"))
    if explicit is not None and any(float(explicit) != value for value in values):
        raise ValueError("Explicit point_value conflicts with imported SymInfoFile PointValue")
    result.pop("point_value", None)
    result.pop("PointValue", None)
    if len(values) == 1:
        result["point_value"] = next(iter(values))
    result["instrument_metadata_by_symbol"] = {
        symbol: metadata[normalize_csv_symbol(symbol)] for symbol in symbols
        if normalize_csv_symbol(symbol) in metadata}
    return result


def instrument_spec(options: Mapping[str, Any], symbols: list[str]) -> dict[str, Any]:
    from photontest.engine.options import resolve_backtest_point_value

    metadata = options.get("instrument_metadata_by_symbol") or {}
    point_value = resolve_backtest_point_value(options, metadata, symbols)
    values = np.broadcast_to(point_value, (len(symbols),)).tolist()
    imported = bool((options.get("realtest_data_bindings") or {}).get("economics"))
    facts = [metadata.get(symbol, {}) for symbol in symbols]
    margins = [float(fact.get("margin", 0) or 0) if imported and
               str(fact.get("asset_class", fact.get("type", ""))).lower().startswith("fut") else 0.
               for fact in facts]
    return {"point_values": values,
            "symbol_margin": margins,
            "native_futures_cash": imported and any(
                str(fact.get("asset_class", fact.get("type", ""))).lower().startswith("fut") for fact in facts)}


def currency_spec(options: Mapping[str, Any], symbols: list[str], data: Mapping[str, Any], intraday: bool,
                  quoted: Mapping[str, str | None] | None = None) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Settings Currency: each symbol's currency and the rates into the account's, one per grid row (the row's close; on
    intraday bars the day before's), what is to say about them, and the results' ``currency`` block. Empty without the option. ``quoted``: the currencies
    the data's loader found; None where it has to ask."""
    from photontest.data import yahoo_currency
    from photontest.data_sources.rates import PARTS, account_rates, currency_code
    from photontest.realtest_execution import normalize_csv_symbol

    account = options.get("currency")
    if not account:
        return {}, [], {}
    metadata = options.get("instrument_metadata_by_symbol") or {}
    facts = [metadata.get(symbol) or metadata.get(normalize_csv_symbol(symbol)) or {} for symbol in symbols]
    quoted = {str(symbol): code if code is not None else yahoo_currency(str(symbol)) for symbol, code in (quoted or {}).items() if symbol in symbols}
    codes = [currency_code(fact.get("price_currency") or fact.get("currency") or quoted.get(str(symbol)))
             for symbol, fact in zip(symbols, facts)]
    days = pd.DatetimeIndex(data.get("dates", pd.DatetimeIndex(data["grid"]))).tz_localize(None).normalize()
    known = {PARTS.get(code, (code,))[0] for code in codes} | {account, "USD"}
    pairs = {}
    for j, symbol in enumerate(symbols):  # AUDUSD, and Yahoo's AUDUSD=X and JPY=X (yen for one dollar)
        name, quoted = str(symbol).upper().removesuffix("=X"), str(symbol).upper().endswith("=X")
        name = f"USD{name}" if quoted and len(name) == 3 else name
        if len(name) == 6 and {name[:3], name[3:]} <= known:
            codes[j] = codes[j] or name[3:]
            a, b = int(data["offsets"][j]), int(data["offsets"][j + 1])
            closes = pd.Series(np.asarray(data["C"][a:b], dtype=float), index=days[np.asarray(data["rows"][a:b])]).dropna()
            pairs[name] = closes.groupby(level=0).last()
    if unknown := [str(symbol) for symbol, code in zip(symbols, codes) if not code]:
        raise ValueError(f"Currency: {account} needs the currency of each symbol, and {', '.join(unknown[:5])}"
                         f"{f' and {len(unknown) - 5} more' if len(unknown) > 5 else ''} have none. Yahoo prices say it; for other "
                         "data write a Currency column in the symbol info file, or price_currency in Python.")
    foreign = sorted(set(codes) - {account})
    futures = [code != account and (str(fact.get("asset_class", fact.get("type", ""))).lower().startswith("fut")
                                    or float(fact.get("point_value") or 1) != 1) for code, fact in zip(codes, facts)]
    rows, notes, sources = account_rates(account, foreign, days[:1].append(days) - pd.to_timedelta([1] + [0] * len(days), unit="D"), pairs, before=intraday)
    return {"rates": [np.ones(len(days) + 1).tolist(), *(row.tolist() for row in rows)],
            "rate_of": [0 if code == account else 1 + foreign.index(code) for code in codes],
            "foreign_futures": futures, "commission_in_account": options.get("comm_currency") == "account",
            "money_changed": [PARTS.get(code, (code,))[0] != account and not future for code, future in zip(codes, futures)],
            "currency_cost_bps": float(options.get("currency_cost_bps") or 0.0)}, notes, {
        "account": account, "symbols": dict(zip(map(str, symbols), codes)), "sources": sources, "dates": list(days),
        "futures": [str(symbol) for symbol, future in zip(symbols, futures) if future],  # only their gain is converted
        "rates": {code: row[1:].tolist() for code, row in zip(foreign, rows)}}


#: Where a market closes hours before Europe's, and where hours after it, by the currency of its stocks.
_EARLY = {"JPY", "AUD", "NZD", "HKD", "CNY", "KRW", "TWD", "SGD", "INR", "THB", "IDR", "MYR", "PHP"}
_LATE = {"USD", "CAD", "MXN", "BRL"}


def several_markets_notes(strategies: list[Any], options: Mapping[str, Any], currencies: Mapping[str, str]) -> list[str]:
    """What to know when one account holds stocks of markets that close at different times."""
    first: dict[int, str] = {}
    for symbol, code in currencies.items():
        first.setdefault(-1 if code in _EARLY else 1 if code in _LATE else 0, symbol)
    if len(first) < 2:
        return []
    early, late = first[min(first)], first[max(first)]
    notes = []
    if names := [str(st.name) for st in strategies if "this_close" in (getattr(st, "entry_time", ""), getattr(st, "exit_time", ""))]:
        notes.append(f"{names[0]} trades at the close of the day it decides on, and {early} closes hours before {late}: a rule for {early} that "
                     f"reads {late}'s close of the same day looks ahead. Use NextOpen, or only the symbol's own prices.")
    if options.get("calendar"):
        notes.append(f"Calendar: {options['calendar']} leaves out the days that exchange is shut, also for the symbols of other "
                     "markets. Without the line each symbol keeps its own days.")
    return notes


def maintenance_spec(options: Mapping[str, Any]) -> dict[str, Any]:
    margin = float(options.get("futures_margin", options.get("FuturesMargin", 0)) or 0)
    margin = margin if np.isfinite(margin) and margin >= 0 else 0.
    fraction = float(options.get("maintenance_margin_frac", .5) or .5)
    fraction = fraction if np.isfinite(fraction) and fraction > 0 else .5
    mode = str(options.get("maintenance_action_mode") or "warn_only").strip().lower()
    if mode not in {"warn_only", "propose_conservative", "schedule_conservative"}:
        raise ValueError("maintenance_action_mode must be 'warn_only', 'propose_conservative', or 'schedule_conservative'")
    try:
        attempts = int(options.get("maintenance_max_attempts", 3))
    except (ValueError, TypeError, OverflowError):
        attempts = 3
    return {"futures_margin": margin, "maintenance_margin_frac": fraction,
            "maintenance_action_mode": mode, "maintenance_max_attempts": attempts if attempts >= 1 else 3}


def maintenance_results(rows: Any) -> list[dict[str, Any]] | None:
    if rows is None:
        return None
    return [{"observed_at": row, "status": status, "equity": equity, "requirement": requirement,
             "deficit": deficit, "ordering_policy": ordering,
             "proposed_actions": tuple({"strategy_index": si, "symbol_index": symbol, "quantity": quantity,
                 "maintenance_relief": relief, "estimated_liquidation_cost": 0., "reduction_only": True}
                 for si, symbol, quantity, relief in actions), "reason_codes": tuple(reasons)}
            for row, status, equity, requirement, deficit, ordering, actions, reasons in rows]


def bind_instrument_nodes(program: Any, options: Mapping[str, Any], symbols: list[str],
                          input_fields: tuple[str, ...] = ()) -> None:
    """Bind imported static economics to input nodes; never evaluate a formula in Python."""
    from photontest.engine.rust.lower import Node

    fields = {str(item["column"]).lower(): item["field"] for item in
              (options.get("realtest_data_bindings") or {}).get("metadata", [])
              if item.get("kind") == "instrument"}
    if set(fields) & {name.lower() for name in input_fields}:
        raise ValueError("Imported SymInfo economics collide with supplied input columns")
    defaults = {"point_value": 1., "tick_size": 0., "margin": 0.}
    metadata = options.get("instrument_metadata_by_symbol") or {}
    for ident, node in enumerate(program.nodes):
        if node.op.startswith("syminfo:") and node.op[8:] in fields:
            field = fields[node.op[8:]]
            # Preserve the producer clock; static symbol facts have the same value on every row.
            values = tuple(float(metadata.get(symbol, {}).get(field, defaults[field])) for symbol in symbols)
            program.nodes[ident] = Node("symbol_value", (), values, node.clock)


def bind_list_nodes(program: Any, options: Mapping[str, Any], symbols: list[str]) -> None:
    """InList(...) and ListNum: one number per symbol, whatever the bar."""
    from photontest.engine.rust.lower import Node
    from photontest.tf_resolve import bind_realtest_list_constants

    lists = bind_realtest_list_constants(options.get("realtest_data_bindings") or {}, symbols, 1, dtype=np.dtype("float64"))
    for ident, node in enumerate(program.nodes):
        if node.op.startswith("syminfo:") and node.op[8:] in lists:
            program.nodes[ident] = Node("symbol_value", (), tuple(lists[node.op[8:]].values[0].tolist()), node.clock)


def roll_inputs(frame: Any, strategies: list[Any], options: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    from photontest.futures_identity import (
        attached_roll_costs_from_frame, validate_authored_roll_events, validate_roll_cost_contract,
    )

    columns = getattr(frame, "columns", ())
    authored = any(getattr(strategy, "roll_cost", None) not in (None, "") for strategy in strategies)
    present = authored or any(name in columns for name in ("futures_roll_cost", "FuturesRollCost", "futures_roll_event_id"))
    declared = options.get("roll_cost_policy")
    if not present and declared is None and str(options.get("continuous_futures_policy") or "not_applicable") == "not_applicable":
        return {}, {}
    if not isinstance(frame, pd.DataFrame):
        raise RustUnsupported("roll inputs require a frame or a prepared roll cache")
    if present and not authored and not frame.attrs.get("futures_roll_provenance"):
        raise RustUnsupported("futures roll-cost input has no source provenance; test-hook-only inputs remain refused")
    matrices = attached_roll_costs_from_frame(frame)
    dates = pd.DatetimeIndex(frame.index.get_level_values("date").unique()).sort_values()
    from photontest.engine.rust.source_cache import level_unique
    symbols = list(level_unique(frame.index, "symbol"))
    if authored:
        validate_authored_roll_events(matrices, dates=dates, symbols=symbols)
    policy = validate_roll_cost_contract(matrices,
        continuous_futures_policy=options.get("continuous_futures_policy", "not_applicable"),
        declared_policy=declared, expected_shape=(len(dates), len(symbols)))
    basis = matrices.get("futures_roll_cost_basis")
    if basis not in (None, "", "legacy_directional_gap", "absolute_notional_v1"):
        raise ValueError(f"unsupported futures_roll_cost_basis: {basis!r}")
    provenance = matrices.get("futures_roll_provenance")
    source = ("explicit_none" if policy == "none" else
              str((provenance or {}).get("cost_source") or matrices.get("roll_cost_source")))
    raw_scale = options.get("roll_cost_bps", options.get("RollCostBps"))
    scale = 1.
    if raw_scale is not None:
        try:
            bps = float(raw_scale)
        except (ValueError, TypeError):
            bps = float("nan")
        if np.isfinite(bps) and bps >= 0.:
            scale = bps / 10000.
    return ({"roll_cost_absolute": basis == "absolute_notional_v1",
             "roll_scale": scale, "attribute_roll_per_trade": bool(options.get("attribute_roll_per_trade")) or authored},
            {"roll_provenance": provenance, "roll_cost_policy": policy, "roll_cost_source": source,
             "_trade_matrices": matrices})
