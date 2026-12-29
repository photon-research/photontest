# SPDX-License-Identifier: MIT
"""Whole RTS scripts as parts of a weights book (``Script(...)`` in a ``Node:``, ``t.script`` in Python).

``embed`` reads a script, composes it (``Include`` files inlined), checks it statically and embeds its text and its
symbol lists, so a run never reads them from disk again. ``event_weights``
runs it as a model on its own capital over the fold's bars (Rust core, private run option ``_event_holdings``) and
turns its holdings after each close and after the dry-run next open into weights: ``close * C / E`` and
``open * C / E``, valued at the decision close ``C`` and divided by its own equity ``E``.

The script's own ``Import`` section and ``Settings: DataFile`` are left out (the book supplies the bars); its
``IncludeList`` and ``ExcludeList`` choose its symbols.

A script that is itself a weights book (``Node:`` sections and one strategy that reads its root unmodified) is no
model: ``embed`` gives its Nodes as a subtree of the book instead (``{"subtree": ...}``), each Node name prefixed
with the part's name (``<part>__<node>``), and nothing runs it as a script. Any other script runs as a model, target
strategies (DynamicSizing, TargetNextOpen, TargetThisClose) and Node sections its strategy changes included.
"""
from __future__ import annotations

from contextvars import ContextVar, copy_context
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import numpy as np
import pandas as pd

#: The resolved script files being embedded, outermost first: a script that embeds one of them is a cycle.
_EMBEDDING: ContextVar[tuple[str, ...]] = ContextVar("photontest_script_embedding", default=())

#: The scripts a script's own Nodes embed while it is imported (its direct Script parts, a weights script's included).
_NESTED: ContextVar[list[str] | None] = ContextVar("photontest_script_nested", default=None)

_LIST_KEYS = ("includelist", "excludelist")
#: What a weights script (a subtree) may write besides its Nodes: its strategy's fields and its Settings items. The
#: rest would change how its weights trade, which is the book's strategy's work.
_BOOK_FIELDS = ("Weights", "DynamicSizing", "QtyType", "TargetNextOpen", "TargetThisClose")
_BOOK_SETTINGS = ("DataFile", "StartDate", "EndDate", "AccountSize", "BarSize", "TestName")
_NOTICE_FIELDS = (("entry_stop", "EntryStop"), ("entry_limit", "EntryLimit"), ("exit_stop", "ExitStop"),
                  ("exit_limit", "ExitLimit"))


class ScriptPartError(ValueError):
    """A script part that cannot be embedded or run; the message names the script."""


def _model_text(text: str) -> str:
    """The script without what the book supplies: its Import section and each Settings DataFile line become blank
    lines, so every other line keeps its number."""
    from photontest.rts_import import _RX_KEYVAL, _RX_TOP_SECTION, _is_section_header

    out, section = [], None
    for line in text.splitlines():
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
        item = _RX_KEYVAL.match(line)
        drop = section == "import" or (section in ("settings", "testsettings") and item is not None
                                        and item.group(1).casefold() == "datafile")
        out.append("" if drop else line)
    return "\n".join(out) + "\n"


def _has_import(text: str) -> bool:
    """Whether ``text`` has an Import section."""
    from photontest.rts_import import _RX_TOP_SECTION, _is_section_header

    section = None
    for line in text.splitlines():
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
            if section == "import":
                return True
    return False


def _lists(text: str, path: Path) -> dict[str, Any]:
    """The script's own symbols from its Import section: ``symbols`` (its IncludeList symbols, None for every symbol of
    the book) and ``exclude`` (its ExcludeList symbols). List files are read here."""
    from photontest.realtest_execution import read_csv_symbol_lists
    from photontest.rts_import import _RX_KEYVAL, _RX_TOP_SECTION, _is_section_header

    declarations: dict[str, list[str]] = {key: [] for key in _LIST_KEYS}
    section = None
    for line in text.splitlines():
        if _is_section_header(line, section=section):
            section = _RX_TOP_SECTION.match(line).group(1).casefold()
            continue
        item = _RX_KEYVAL.match(re.sub(r"\s*//.*$", "", line))
        if section == "import" and item is not None and item.group(1).casefold() in _LIST_KEYS:
            declarations[item.group(1).casefold()].append(item.group(2).strip())
    if not any(declarations.values()):
        return {"symbols": None, "exclude": []}
    try:
        includes, excludes, _groups = read_csv_symbol_lists(declarations, source_path=path)
    except (ValueError, OSError) as exc:
        raise ScriptPartError(f"{path.name}: {exc}") from None
    if includes is None:
        return {"symbols": None, "exclude": sorted(excludes)}
    return {"symbols": [spelling for key, spelling in includes.items() if key not in excludes], "exclude": []}


def _refusals(authored: Any, config: Mapping[str, Any]) -> list[str]:
    """What a script part cannot hold, read without data (the rest is refused by the Rust core at run time)."""
    options = config.get("engine_options") or {}
    found = []
    if authored.offsets is not None:
        found.append("an Offsets section (an offset set is several runs; run it side by side)")
    if str(options.get("timeframe") or "1d") != "1d" or options.get("tf_data"):
        found.append("intraday or other-timeframe bars (a script part runs on the book's daily bars)")
    if any(re.match(r"\s*Times\b", fields.get("Slot", ""), re.I) for fields in authored.nodes.values()):
        found.append("Nodes with decision times (Slot: Times); put its Node sections in a file and Include that")
    if authored.learns:
        found.append("Learn items (they read model files at run time)")
    if authored.source_model.data_value_files or any(
            str(key).casefold() == "datavaluefile" for key, _value in authored.data_items):
        found.append("DataValueFile (a file read at run time; the book supplies the data)")
    bindings = options.get("realtest_data_bindings") or {}
    if bindings.get("events") or bindings.get("metadata") or bindings.get("economics"):
        found.append("Event, symbol information or economics data (files the book does not pass)")
    if bindings.get("lists"):
        found.append("list membership formulas (InList, ListNum, #ByListNum; its lists choose its symbols only)")
    raw = {str(key).casefold(): value for key, value in authored.source_model.execution_settings.raw_fields.items()}
    for name in ("FeesList", "CashList", "EventList", "EventListFile", "Funding"):
        if name.casefold() in raw:
            found.append(f"Settings {name} (a file or data the book does not pass)")
    return found


def _book_refusals(authored: Any, config: Mapping[str, Any], lists: Mapping[str, Any]) -> list[str]:
    """Why a script with Nodes cannot stand in the book as a subtree (it then runs as a model): anything but its Nodes
    and one strategy that reads one root Node at both events, unmodified (the book's own strategy trades the
    weights)."""
    from photontest.columns import is_script_column_spec

    found = []
    readers = [strategy for strategy in authored.strategies if not strategy.is_benchmark
               and any(key.casefold() == "weights" or str(value).strip() in authored.node_reads
                       for key, value in strategy.fields.items())]
    if len(readers) != len(authored.strategies):
        found.append("it has strategies or benchmarks beside the one that reads its Nodes")
    allowed = {name.casefold() for name in _BOOK_FIELDS}
    for strategy in readers:
        for key in strategy.fields:
            if key.casefold() not in allowed:
                found.append(f"its strategy {strategy.name} sets {key}")
    outs = {str(spec["config"].get("out")) for spec in (config.get("engine_options") or {}).get("feature_providers")
            or () if isinstance(spec, Mapping) and is_script_column_spec(spec) and spec["config"].get("tree")}
    nodes = {node for node, _event in authored.node_reads.values()}
    if len(readers) != 1 or len(nodes) != 1 or len(authored.node_reads) != 2 \
            or not outs <= {"book_open", "book_close"}:
        found.append("its strategy does not read one root Node at both events")
    for node in nodes:
        if authored.nodes.get(node, {}).get("EventOverlays"):
            found.append(f"its root Node '{node}' has EventOverlays")
    raw = authored.source_model.execution_settings.raw_fields
    for key in raw:
        if key.casefold() not in {name.casefold() for name in _BOOK_SETTINGS}:
            found.append(f"it sets Settings {key}")
    if authored.templates or authored.template:
        found.append("it has Template sections")
    if authored.stats_groups:
        found.append("it has StatsGroup sections")
    if lists["symbols"] is not None or lists["exclude"]:
        found.append("it has an IncludeList or ExcludeList")
    return found


def _prefixed(item: Mapping[str, Any], prefix: str) -> dict[str, Any]:
    """A node spec with its name and its child nodes' names prefixed ``<prefix>__``."""
    return {**item, "name": f"{prefix}__{item['name']}",
            "parts": [{"node": _prefixed(part["node"], prefix)} if "node" in part else part for part in item["parts"]]}


def _notice(name: str, config: Mapping[str, Any]) -> str | None:
    """The owner's trade-off, once per script part: its intraday orders act only at the next open or close."""
    for strategy in config.get("strategies") or ():
        for key, field in _NOTICE_FIELDS:
            if str(strategy.get(key) or "").strip():
                break
        else:
            exit_time = str(strategy.get("exit_time") or "")
            if ":" not in exit_time:
                continue
            field = "ExitTime"
        return (f"Script '{name}' has intraday orders ({field} in strategy {strategy.get('name')}); in a blend they "
                "act only at the next open or close. To trade them as orders, run the script side by side as its own "
                "sleeve.")
    return None


def _import(path: Path, text: str, params: Mapping[str, Any]) -> tuple[Any, Any, dict[str, Any], list[Any]]:
    """(the parsed script, its source index, its imported config, its notes) of the model text ``text``."""
    from photontest.realtest_execution import prepare
    from photontest.rts_check import SourceIndex, script_notes
    from photontest.rts_import import parse_rts_text

    authored = parse_rts_text(text, source_path=path)
    index = SourceIndex(authored, root_text=text)
    names = {key.casefold(): key for key in authored.parameters}
    unknown = [key for key in params if key.casefold() not in names]
    if unknown:
        raise ScriptPartError(f"{path.name} has no Parameters item {unknown[0]!r}"
                              + (f" (its Parameters are {', '.join(authored.parameters)})" if names else ""))
    overrides = {names[key.casefold()]: value for key, value in params.items()}
    config, notes, _ = prepare(path, authored, index, parameters=overrides or None, read_bars=False, refuse=False)
    return authored, index, config, [*notes, *script_notes(config)]


def embed(path: str | Path, params: Mapping[str, Any], *, base: str | Path | None = None, name: str = "",
          origin: str | None = None) -> dict[str, Any]:
    """The script part spec of ``path`` (relative to ``base``, the folder of the file its Node is written in) with
    Parameters overrides ``params``: ``{"path", "files": {path: composed text}, "lists": {path: lists}, "targets":
    [module:NAME ...], "params"}`` and, outside the spec, ``notice`` (the intraday-orders warning or None). Paths in
    the spec are relative to ``base`` (so the book's version key does not move with its folder); absolute without
    one. A pure weights script gives ``{"subtree": {"nodes": [...], "event_overlays": []}, "notice"}`` instead: its root's
    book-level nodes, named ``<name>__<node>``. ``origin``: the file the Node is written in (a cycle through it is
    refused). Raises ScriptPartError naming every problem."""
    from photontest.rts_check import diagnostics_from_notes

    source = Path(path).expanduser()
    if not source.is_absolute():
        source = Path(base or ".") / source
    source = source.resolve()
    key = os.path.relpath(source, Path(base).resolve()).replace(os.sep, "/") if base is not None else str(source)
    params = {str(item): value for item, value in params.items()}
    chain = _EMBEDDING.get()
    if origin and str(Path(origin).resolve()) not in chain:
        chain += (str(Path(origin).resolve()),)
    if str(source) in chain:
        loop = chain[chain.index(str(source)):] + (str(source),)
        raise ScriptPartError("scripts form a cycle: " + " -> ".join(Path(item).name for item in loop))
    if not source.is_file():
        raise ScriptPartError(f"script file not found: {source}")
    from photontest.rts_import import _read_rts_text

    text = _read_rts_text(source, "utf-8-sig")[0]
    outer = _NESTED.get()
    if outer is not None:
        outer.append(str(source))
    nested: list[str] = []
    token, nested_token = _EMBEDDING.set(chain + (str(source),)), _NESTED.set(nested)
    try:
        authored, index, config, notes = _import(source, _model_text(text), params)
    except ScriptPartError:
        raise
    except (ValueError, FileNotFoundError) as exc:
        raise ScriptPartError(f"{source.name}: {exc}") from None
    finally:
        _NESTED.reset(nested_token)
        _EMBEDDING.reset(token)
    errors = [item for item in diagnostics_from_notes(index, notes, levels=("error",))
              if item.severity == "error" and not item.code.startswith("data.")]
    problems = [f"{Path(item.file).name}:{item.line}: {item.message}" for item in errors]
    if _has_import(authored.effective_source):
        problems.append(f"{source.name}: a script part cannot hold an Import section in an Include file (its symbols "
                        "come from its own Import section's IncludeList and ExcludeList; move them there)")
    lists = _lists(text, source)
    # A pure weights script stands in the book as a subtree; any other script with Node sections runs as a model.
    model_reasons = _book_refusals(authored, config, lists) if authored.nodes else []
    subtree = bool(authored.nodes) and not model_reasons
    refusals = _refusals(authored, config)
    if model_reasons and nested:  # a model would embed them again from disk at run time
        refusals.append("Script parts in its Nodes when it runs as a model (its strategy does more than trade one "
                        "root Node unmodified); make the nested script a part of the book, or run it side by side")
    problems += [f"{source.name}: a script part cannot hold {what}" for what in refusals]
    if problems:
        raise ScriptPartError("; ".join(problems))
    from photontest.columns import column_spec_targets, is_script_column_spec

    providers = [spec for spec in (config.get("engine_options") or {}).get("feature_providers") or ()
                 if isinstance(spec, Mapping) and is_script_column_spec(spec)]
    if subtree:
        tree = next(spec["config"]["tree"] for spec in providers if spec["config"].get("tree"))
        notice = next((note.message for note in notes if note.level == "warning"
                       and "intraday orders" in str(note.message)), None)
        return {"subtree": {"nodes": [_prefixed(item, name or source.stem) for item in tree["nodes"]],
                            "event_overlays": []}, "notice": notice}
    targets: list[str] = []
    for spec in providers:
        targets += column_spec_targets(spec.get("config") or {})
    notices = [_notice(name or source.stem, config)]
    if model_reasons:
        notices.insert(0, f"Script '{name or source.stem}' ({source.name}) runs as a model on its own capital, not as "
                          f"its Nodes, because {model_reasons[0]}.")
    return {"path": key, "files": {key: authored.effective_source}, "lists": {key: lists},
            "targets": list(dict.fromkeys(targets)), "params": params,
            "notice": " ".join(item for item in notices if item) or None}


def live_start_problems(tree: Mapping[str, Any], data_start: Any) -> list[str]:
    """Live and paper admission: each script part of the tree spec needs a concrete StartDate, on or after the
    deployment's history start ``data_start`` (None: not compared). Without one the script's path would move with
    the live history window and drift from the tested one."""
    found = []
    for item in tree.get("nodes") or ():
        for part in item.get("parts") or ():
            if "script" not in part:  # script parts stand at the book's level
                continue
            spec = part["script"]
            where = f"script part {item['name']!r} ({Path(spec['path']).name})"
            try:
                start = _lowered(spec["path"], spec["files"], spec.get("lists") or {},
                                 spec.get("params") or {})["start"]
            except ScriptPartError as exc:
                found.append(str(exc))
                continue
            if start is None:
                found.append(f"{where} has no StartDate; live and paper trading need one (Settings StartDate: a "
                             "date), so its path does not move with the live history window")
            elif data_start is not None and start.date() < pd.Timestamp(data_start).date():
                found.append(f"{where} starts on {start.date()}, before the live history (from "
                             f"{pd.Timestamp(data_start).date()}); give it a later StartDate or load more history")
    return found


# --- the run --------------------------------------------------------------------------------------------------------

_LOWERED: dict[str, dict[str, Any]] = {}
_KEEP = 32


def _digest(files: Mapping[str, str], lists: Mapping[str, Any], path: str, params: Any) -> str:
    return hashlib.sha256(json.dumps([path, files, lists, params], sort_keys=True, default=repr).encode()).hexdigest()


def _lowered(path: str, files: Mapping[str, str], lists: Mapping[str, Any], params: Mapping[str, Any]
             ) -> dict[str, Any]:
    """The script's strategies (as imported dicts), run options, capital, start and symbol lists; memo by digest."""
    from photontest.columns import is_script_column_spec
    from photontest.realtest_execution import _photon_options

    key = _digest(files, lists, path, params)
    found = _LOWERED.get(key)
    if found is not None:
        return found
    _authored, _index, config, notes = _import(Path(path), files[path], params)
    errors = [f"{note.path}: {note.message}" for note in notes if note.level == "error"]
    if errors:
        raise ScriptPartError(f"{Path(path).name}: " + "; ".join(errors))
    capital = float(config.get("initial_capital") or 100_000.0)
    options = _photon_options(config, {"initial_capital": capital}, None)
    for name in ("analysis_start", "analysis_end", "end_date", "start_date", "idle_cash"):
        options.pop(name, None)  # the book holds the cash of its parts, and has its own idle_cash
    options["liquidate_on_end"] = False  # a model in the middle of its history
    # The book's look-ahead check reruns the whole part: the script's own column checks would only multiply it.
    options["feature_providers"] = [
        {**spec, "config": {**spec["config"], "causal_check": "off"}} if isinstance(spec, Mapping)
        and is_script_column_spec(spec) else spec for spec in options.get("feature_providers") or ()] or None
    if options["feature_providers"] is None:
        options.pop("feature_providers")
    start = (config.get("engine_options") or {}).get("analysis_start") or config.get("start_date")
    try:
        start = pd.Timestamp(start) if start else None
    except (TypeError, ValueError):
        start = None
    found = {"config": config, "options": options, "capital": capital, "start": start,
             "symbols": lists[path]["symbols"], "exclude": set(lists[path]["exclude"])}
    _LOWERED.pop(key, None)
    _LOWERED[key] = found
    while len(_LOWERED) > _KEEP:
        _LOWERED.pop(next(iter(_LOWERED)))
    return found


#: The data columns a script that is paid corporate actions reads (the Rust core's names, first present wins).
_ACTION_COLUMNS = ("dividend", "dividends", "Dividends", "DIV", "split_ratio")


def script_inputs(path: str, files: Mapping[str, str], lists: Mapping[str, Any], params: Mapping[str, Any]
                  ) -> tuple[str, ...]:
    """The book's data columns the script part reads besides O, H, L, C, V: its own Columns' declared inputs, and the
    dividend and split columns when it is paid corporate actions (``Dividends: True``). The book declares them as its
    inputs; the script gets those the data loads."""
    from photontest.columns import _resolve, is_script_column_spec
    from photontest.realtest_execution import _SEPARATE_ACTION_POLICIES

    options = _lowered(path, files, lists, params)["options"]
    found: list[str] = []
    for spec in options.get("feature_providers") or ():
        config = (spec.get("config") or {}) if isinstance(spec, Mapping) and is_script_column_spec(spec) else {}
        if config.get("target"):
            found += _resolve(f"Column '{config.get('alias')}' of {Path(path).name}", str(config["target"]))[1].inputs
        elif config.get("tree"):  # the script's own Nodes (it runs as a model)
            from photontest.tree._book import _inputs
            from photontest.tree._spec import book_from_spec

            found += _inputs(book_from_spec(config["tree"]))
    policy = str(options.get("corporate_action_policy") or options.get("dividend_policy") or "none").strip().lower()
    if policy in _SEPARATE_ACTION_POLICIES:
        found += _ACTION_COLUMNS
    return tuple(dict.fromkeys(found))


def _isolated(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run ``fn`` in a copied context with the run-scoped variables reset: the script part is a plain backtest, never
    an Orders run, a step session or a live weights step of the run around it."""
    from photontest.engine import orders_mode, session, setup_scheduler
    from photontest.tree import _book

    def body() -> Any:
        for var in (orders_mode._ACTIVE, session._ACTIVE, setup_scheduler._CURRENT):
            var.set(None)
        _book.FOLD.set(_book.FoldSettings())
        return fn(*args, **kwargs)

    return copy_context().run(body)


def _long_frame(bars: Any, symbols: list[str], inputs: tuple[str, ...] = ()
                ) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """The book's bars of ``symbols`` as a (date, symbol) frame: rows with a close only, with the ``inputs`` columns
    the data loads; and the dated series among ``inputs`` as the script's own ``series`` option. The book has aligned
    them to its rows, so each row takes its own value (``stale: missing`` keeps a missing one missing)."""
    fields = {"open": bars.O, "high": bars.H, "low": bars.L, "close": bars.C}
    try:
        fields["volume"] = bars.V
    except Exception:  # no volume in the data: the script reads none
        pass
    loaded = {name: bars[name] for name in inputs if bars.has(name)}
    series = {name: {"values": value, "stale": "missing"} for name, value in loaded.items()
              if isinstance(value, pd.Series)}
    fields.update({name: value for name, value in loaded.items() if name not in series})
    close = fields["close"][symbols].to_numpy(dtype=np.float64)
    keep = np.isfinite(close).ravel()
    index = pd.MultiIndex.from_product([pd.DatetimeIndex(fields["close"].index), symbols], names=["date", "symbol"])
    data = {name: frame[symbols].to_numpy(dtype=np.float64).ravel()[keep] for name, frame in fields.items()}
    return pd.DataFrame(data, index=index[keep]), series


def event_weights(name: str, path: str, files: Mapping[str, str], lists: Mapping[str, Any],
                  params: Mapping[str, Any], bars: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, open) weights of the script part ``name`` on the fold's bars, dates x the bars' symbols: row t holds
    its holdings after t's close and after the dry-run open of t+1, times t's close, over its equity at t's close."""
    from photontest.engine.orders_mode import next_bar_timestamp
    from photontest.engine.run import run_backtest
    from photontest.realtest_execution import _rts_bind_cash_in_out, _strategy_from_dict, normalize_csv_symbol
    from photontest.tree._book import FOLD

    where = f"script part {name!r} ({Path(path).name})"
    like = bars.C
    zero = pd.DataFrame(0.0, index=like.index, columns=like.columns)
    if like.index.normalize().has_duplicates:
        raise ScriptPartError(f"{where}: a script part needs daily bars; these bars have several rows per day")
    lowered = _lowered(path, files, lists, params)
    names = {str(symbol): normalize_csv_symbol(symbol) for symbol in like.columns}  # a list matches as in an Import
    listed = list(lowered["symbols"]) if lowered["symbols"] is not None else list(names)
    excluded = {normalize_csv_symbol(symbol) for symbol in lowered["exclude"]}
    wanted = {key: symbol for symbol in listed if (key := normalize_csv_symbol(symbol)) not in excluded}
    missing = [symbol for key, symbol in wanted.items() if key not in set(names.values())]
    full = not FOLD.get().rerun
    if missing and full:  # a check rerun on cut history may not have listed it yet
        raise ScriptPartError(f"{where}: the script trades {missing[0]}, which the book does not load")
    symbols = [symbol for symbol, key in names.items() if key in wanted]
    if not symbols:
        return zero, zero
    frame, series = _long_frame(bars, symbols, script_inputs(path, files, lists, params))
    if frame.empty:
        return zero, zero
    config, options = lowered["config"], dict(lowered["options"], **({"series": series} if series else {}))
    dates = pd.DatetimeIndex(frame.index.get_level_values("date").unique()).sort_values()
    options.update(core="rust_only", _event_holdings=True,
                   _event_next_timestamp=next_bar_timestamp(dates, timeframe="1d",
                                                            calendar=options.get("calendar"))[0])
    if lowered["start"] is not None:
        options["analysis_start"] = lowered["start"].strftime("%Y-%m-%d")
    parameters = config.get("parameters") if isinstance(config.get("parameters"), Mapping) else {}
    try:
        strategies = [_strategy_from_dict(item, parameters=parameters) for item in _rts_bind_cash_in_out(config, frame)
                      if isinstance(item, Mapping)]
        result = _isolated(run_backtest, strategies[0] if len(strategies) == 1 else strategies, frame,
                           lowered["capital"], options)
    except Exception as exc:
        raise ScriptPartError(f"{where}: {type(exc).__name__}: {exc}") from exc
    record = result["event_holdings"]
    rows, held_symbols = pd.DatetimeIndex(record["dates"]), [str(symbol) for symbol in record["symbols"]]
    equity = np.asarray(result["equity"], dtype=np.float64)
    price = like.reindex(index=rows, columns=held_symbols).ffill().to_numpy(dtype=np.float64)
    close_held = np.asarray(record["close"], dtype=np.float64)
    open_held = np.where(np.isnan(record["open"]), close_held, np.asarray(record["open"], dtype=np.float64))
    if full and not (close_held.any() or open_held.any()) and record["trades"]:
        raise ScriptPartError(f"{where}: the script traded but held nothing at any open or close (its trades open "
                              "and close inside the day); run it side by side as its own sleeve")
    bad = np.flatnonzero(equity <= 0)
    if bad.size:
        raise ScriptPartError(f"{where}: its equity is {equity[bad[0]]:.2f} on {rows[bad[0]].date()} (at or below "
                              "zero); its weights are fractions of its equity")
    value = np.nan_to_num(price, nan=0.0) / equity[:, None]

    def framed(holdings: np.ndarray) -> pd.DataFrame:
        out = pd.DataFrame(holdings * value, index=rows, columns=held_symbols)
        return out.reindex(index=like.index, columns=like.columns).ffill().fillna(0.0)

    return framed(close_held), framed(open_held)


__all__ = ["ScriptPartError", "embed", "event_weights", "live_start_problems", "script_inputs"]
