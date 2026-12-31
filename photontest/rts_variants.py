"""Source-number sweeps and independent RTS strategy/StatsGroup runs.

Public API: list_numbers(path, source_text=None) returns stable names, values and
1-based, end-exclusive authored spans. prepare_sweep returns a picklable plan;
execute_plan runs it with at most four processes; sweep_script combines both.
make_variant returns exact edited authored files plus an expanded execution
snapshot. Includes are expanded using the importer's original path/namespace
rules, then edited at mapped token spans; the original files are never written.
run_rts receives the original root path so relative root data paths retain meaning.
variant_source sets Parameters by name and keeps or drops Strategy blocks; run_script
runs that text through run_rts.

Desk API (RTS sessions): GET /api/sessions/{id}/script-numbers;
POST .../script-sweeps {numbers:[name], mode:"list"|"pct"|"random",
values:{name:[...]}, pct:10, n:5, seed:0, workers:1, data?:path|object};
POST .../alone-runs {workers:1, data?:path|object, portfolio_run_id?:id}.
Both accept engine_options (including core: python|rust).
Both POSTs return an existing SweepOut (201). GET .../script-sweeps/{sweep_id}
returns {sweep, runs, analysis}; existing /ws/sweeps events report progress.
Analysis contains variants (metrics, daily equity), equity_fan, number_curves,
and grid, or units and missed_trades for alone jobs. Failed trials stay visible.
MCP list_numbers/sweep_script/alone_runs use these routes when Desk is running.
"""
from __future__ import annotations

from collections import Counter
import hashlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import product
from functools import partial
import json
import math
import multiprocessing
import os
from pathlib import Path
from numbers import Real
import random
import re
import signal
import tempfile
import time

from photontest.rts_check import SourceIndex
from photontest.rts_import import parse_rts_text

METRICS = ("NetProfit", "CAGR", "MaxDD", "Sharpe", "MAR", "Trades")
_WORKER_DATA = None


def _read(path):
    # Preserve authored newlines for byte-exact edits (the importer normalizes them).
    raw = Path(path).read_bytes()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252")


def _offset(text, line, col):
    return sum(map(len, text.splitlines(keepends=True)[:line - 1])) + col - 1


def _snapshot(script, source_text=None, file_bindings=None):
    """(path, parsed, index, files). A path ``file_bindings`` names stays as written in ``effective_source`` (its
    placeholders unexpanded), as ``photontest -test`` reads the script, so the same bindings bind it in a job."""
    path = Path(script).expanduser().resolve()
    text = source_text if source_text is not None else _read(path)
    parsed = parse_rts_text(text, source_path=path, _file_bindings=dict(file_bindings or {}))
    index = SourceIndex(parsed, root_text=text)
    files = {str(path): text}
    for file, _ in parsed.source_origins:
        if file and file not in files:
            files[file] = _read(file)
    return path, parsed, index, files


def outgoing(script, text=None):
    """What a program sends PhotonLive for a script (``text``: instead of the file's own): its name and its text with the Includes in place. Then the
    fingerprint a Test has of it, and what turns the places in an answer (or a text) into the files and lines here, and gives a price file
    here its cure (``live_check.price_file_cure``)."""
    from photontest.live_check import PRICE_FILE, price_file_cure
    # Line ends are no change.
    path, parsed, _, files = _snapshot(script, (_read(Path(script).expanduser()) if text is None else text).replace("\r\n", "\n"))

    def place(found):
        file, line = (parsed.source_origins[int(found[1]) - 1:] or [("", found[1])])[0]
        return f"{Path(file or path).name}:{line}"

    def here(said):
        if isinstance(said, str):
            return re.sub(re.escape(path.name) + r":([1-9]\d*)", place, said)
        rows = [{key: here(words) for key, words in row.items()} for row in said["problems"]]
        return {**said, "problems": [{**row, **price_file_cure(path, files[str(path)], row["fix"])} if row["problem"] == PRICE_FILE else row
                                     for row in rows]}
    return {"script": path.name, "text": parsed.effective_source}, _source_hash(files), here


def _numbers(index, root):
    from photontest.expr_ast import Number, UnaryOp, walk
    from photontest.expr_parser import ExpressionSyntaxError, _parser, parse_expression

    rows = []
    seen = set()
    from photontest.rts_import import _normalize_rts_date
    date_input = next((index.value_text(e) for e in reversed(index.entries)
                       if e.section in {"settings", "testsettings"} and e.key == "dateinput"), "MDY")
    sections = {"strategy", "benchmark", "template", "data", "library", "parameters",
                "settings", "testsettings", "statsgroup", "combined", "node"}
    from photontest.rts_import import ensemble_calls
    # Inline Ensemble calls with the same text are one axis (B26): a number in one of them is linked to the others.
    uses = Counter(key for entry in index.entries if entry.key is not None and entry.section in {"strategy", "data"}
                   for _, _, key, _ in ensemble_calls(index.value_text(entry)))
    for entry in index.entries:
        if entry.key is None or entry.section not in sections:
            continue
        from photontest.rts_import import _PATH_FIELDS
        if entry.key in {key.casefold() for key in _PATH_FIELDS} or entry.key in {"datavaluefile", "filename", "file"}:
            continue
        value = index.value_text(entry)
        # Calendar dates and paths are values, not numeric expression literals.
        if (entry.section in {"settings", "testsettings"} and entry.key in {"startdate", "enddate"}
                and _normalize_rts_date(value, date_input=date_input) is not None):
            continue
        spans = []
        try:
            tree = parse_expression(value)
            negatives = {id(node.operand) for node in walk(tree)
                         if isinstance(node, UnaryOp) and node.op == "-" and isinstance(node.operand, Number)}
            for node in walk(tree):
                if isinstance(node, Number) and node.span:
                    start, end = node.span
                    if id(node) in negatives:
                        sign = value.rfind("-", 0, start)
                        if not value[sign + 1:start].strip():
                            start = sign
                    spans.append((start, end))
        except ExpressionSyntaxError:
            spans = []
        if not spans:
            # Native '=' and Parameters ranges aren't expression grammar. Reuse
            # its positioned lexer, masking strings and stepping over native
            # punctuation without ever matching digits independently.
            masked = re.sub(r"\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'", lambda m: " " * len(m[0]), value)
            tokens = []
            cursor = 0
            from lark.exceptions import UnexpectedCharacters
            while cursor < len(masked):
                try:
                    for token in _parser.lex(masked[cursor:]):
                        tokens.append((token.type, str(token), cursor + token.start_pos, cursor + token.end_pos))
                    break
                except UnexpectedCharacters as exc:
                    pos = cursor + exc.pos_in_stream
                    tokens.append(("NATIVE", masked[pos], pos, pos + 1))
                    cursor = pos + 1
            for i, (kind, token, start, end) in enumerate(tokens):
                if kind != "NUMBER":
                    continue
                if i and tokens[i - 1][1] == "-" and (i == 1 or tokens[i - 2][1].lower() in {",", "to", "step", "(", "=", ":", "+", "-", "*", "/", ">", "<"}):
                    start = tokens[i - 1][2]
                spans.append((start, end))
        # The length of a shorthand such as MA20: no number of its own, so only a caller that names it moves it.
        short = {match.span(1) for match in _SHORTHAND.finditer(value)} if entry.section != "parameters" else set()
        spans += sorted(short)
        chars = index._value_chars(entry)
        linked = [(start, end) for start, end, key, _ in ensemble_calls(value) if uses[key] > 1]
        for start, end in spans:
            loc = index.value_location(entry, start, end)
            identity = (loc.file, loc.line, loc.col, loc.end_line, loc.end_col)
            if identity in seen:
                continue
            seen.add(identity)
            label = entry.key if entry.section == "parameters" else f"{entry.name or entry.section}.{entry.key}"
            name = f"{label}@{loc.line}:{loc.col}"
            if Path(loc.file) != root:
                name = f"{loc.file}::{name}"
            first, last = chars[start][1], chars[end - 1][1]
            rows.append({"name": name, "value": float(value[start:end].replace(" ", "")),
                         **asdict(loc), "_effective": (first[0] + 1, first[1] + 1, last[0] + 1, last[1] + 2),
                         "_at": (entry.section, entry.key, value, start, end)})
            if (start, end) in short:
                rows[-1]["_shorthand"] = True
            call = next((value[a:b] for a, b in linked if a <= start < b), None)
            if call is not None:
                rows[-1]["_linked"] = call
    return rows


def list_numbers(script, *, source_text=None):
    path, _, index, _ = _snapshot(script, source_text)
    return [{k: v for k, v in row.items() if not k.startswith("_")} for row in _numbers(index, path) if "_shorthand" not in row]


def _replace(text, patches):
    for start, end, value in sorted(patches, reverse=True):
        text = text[:start] + value + text[end:]
    return text


def _refuse_linked(rows, names):
    """A number inside an inline Ensemble call written more than once is one axis (B26); one edit would split it."""
    by_name = {row["name"]: row for row in rows}
    for name in names:
        if "_linked" in by_name.get(name, {}):
            raise ValueError(f"Script number {name} is in {by_name[name]['_linked']}, which is written more than once "
                             "and is one Ensemble axis; editing one place would split it. Name the axis instead: an "
                             "Ensemble: line with a Parameters list, then change the Parameters values")


def make_variant(script, replacements, *, source_text=None):
    path, parsed, index, files = _snapshot(script, source_text)
    rows = _numbers(index, path)
    _refuse_linked(rows, replacements)
    return _variant(str(path), parsed.effective_source, files, rows, replacements)


def _variant(path, effective, files, rows, replacements):
    by_name = {row["name"]: row for row in rows}
    patches = {file: [] for file in files}
    expanded = []
    for name, value in replacements.items():
        if name not in by_name:
            raise ValueError(f"Unknown script number: {name}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("Replacement numbers must be finite")
        row = by_name[name]
        rendered = str(int(value)) if float(value).is_integer() else repr(float(value))
        patches[row["file"]].append((_offset(files[row["file"]], row["line"], row["col"]),
                                     _offset(files[row["file"]], row["end_line"], row["end_col"]), rendered))
        a, b, c, d = row["_effective"]
        expanded.append((_offset(effective, a, b), _offset(effective, c, d), rendered))
    edited = {file: _replace(text, patches[file]) for file, text in files.items()}
    # No Include: retain comments/newlines byte for byte in the execution buffer.
    execution = edited[path] if len(files) == 1 else _replace(effective, expanded)
    return {"source_text": edited[path], "files": edited, "execution_text": execution}


def prepare_sweep(script, numbers=None, *, source_text=None, mode="list", values=None,
                  pct=10, n=5, seed=0, workers=1, data=None, engine_options=None, file_bindings=None):
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer between 1 and 4")
    if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 10000:
        raise ValueError("n must be an integer between 1 and 10000")
    if not math.isfinite(pct) or pct < 0:
        raise ValueError("pct must be finite and nonnegative")
    path, parsed, index, files = _snapshot(script, source_text, file_bindings)
    rows = _numbers(index, path)
    lookup = {row["name"]: row for row in rows}
    selected = list(numbers) if numbers is not None else [name for name in lookup if not {"_linked", "_shorthand"} & lookup[name].keys()]
    if not selected or len(set(selected)) != len(selected) or any(name not in lookup for name in selected):
        raise ValueError("Select distinct names returned by list_numbers")
    _refuse_linked(rows, selected)
    values = values or {}
    if isinstance(values, list) and len(selected) == 1:
        values = {selected[0]: values}
    if not isinstance(values, dict) or set(values) - set(selected):
        raise ValueError("values must map selected number names to lists")
    axes = {}
    for name in selected:
        base = lookup[name]["value"]
        delta = abs(base) * pct / 100
        axes[name] = values.get(name, [base] if n == 1 else [base - delta + 2 * delta * i / (n - 1) for i in range(n)])
        if mode == "pct" and name not in values and float(base).is_integer():
            # A whole number (a length, a count) stays whole; steps that round to the same one run once.
            axes[name] = list(dict.fromkeys(float(math.floor(value + 0.5)) for value in axes[name]))
        if not axes[name] or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in axes[name]):
            raise ValueError("values must contain nonempty finite numeric lists")
    if mode == "random":
        rng = random.Random(seed)
        if all(name in values for name in selected):
            # Finite grid: draw distinct combinations (without replacement), at most the whole grid.
            choices = [list(dict.fromkeys(axes[name])) for name in selected]
            total = math.prod(map(len, choices))
            if n >= total:
                indices = list(range(total))
                rng.shuffle(indices)
            else:
                picked = {}
                while len(picked) < n:
                    picked.setdefault(rng.randrange(total), None)
                indices = list(picked)
            combos = []
            for index in indices:
                combo = {}
                for name, options in zip(reversed(selected), reversed(choices)):
                    index, pick = divmod(index, len(options))
                    combo[name] = options[pick]
                combos.append({name: combo[name] for name in selected})
        else:
            combos = [{name: rng.choice(axes[name]) if name in values else
                       rng.uniform(min(axes[name]), max(axes[name])) for name in selected} for _ in range(n)]
    elif mode in {"list", "pct"}:
        if mode == "list" and any(name not in values for name in selected):
            raise ValueError("list mode requires values for every selected number")
        if math.prod(map(len, axes.values())) > 10000:
            raise ValueError("Sweep exceeds 10000 variants")
        combos = [dict(zip(selected, vals)) for vals in product(*axes.values())]
    else:
        raise ValueError("mode must be list, pct or random")
    jobs = []
    for i, combo in enumerate(combos):
        variant = _variant(str(path), parsed.effective_source, files, rows, combo)
        jobs.append({"variant_id": str(i + 1), "numbers": combo, "path": str(path),
                     **variant, "data": data, "engine_options": engine_options,
                     **({"file_bindings": file_bindings} if file_bindings else {})})
    return {"kind": "script", "mode": mode, "workers": workers, "seed": seed,
            "numbers": [{k: v for k, v in row.items() if not k.startswith("_")} for row in rows
                        if "_shorthand" not in row or row["name"] in selected],
            "selected": selected, "files": files, "data": data, "jobs": jobs}


def _resolved_path(text, script):
    """A script path as the file it names, for comparing two spellings: placeholders (``?ScriptPath?``) expanded as
    the importer does, relative to the script's folder, resolved and casefolded."""
    from datetime import datetime

    from photontest.rts_import import _expand_rts_path

    script = Path(script)
    value = Path(_expand_rts_path(str(text).strip().strip('"'), script, datetime.now(), strict=False)).expanduser()
    return str((value if value.is_absolute() else script.parent / value).resolve()).casefold()


def run_variant(job, *, _loaded_data=None):
    from photontest.realtest_execution import run_rts
    from photontest.app_services.worker.worker_main import _rts_result_model
    from photontest.metrics.calculator import calendar_dates, daily_returns
    import pandas as pd

    started = time.monotonic()
    row = {key: job[key] for key in ("variant_id", "numbers") if key in job}
    if "unit" in job:
        row["unit"] = job["unit"]
    try:
        with tempfile.TemporaryDirectory(prefix="rts-variant-") as folder:
            given = job.get("file_bindings") or {}
            authored = parse_rts_text(job["execution_text"], source_path=job["path"], _file_bindings=dict(given))
            fields = authored.source_model.execution_settings.raw_fields
            # Isolate exports even if the authored script names an absolute file. A caller's binding of an output
            # (matched as a resolved path, placeholders expanded, in any case) is dropped, so a run never writes
            # outside its folder.
            bindings = {value.strip().strip('"'): str(Path(folder) / f"{key}.csv") for key, value in fields.items()
                        if key.casefold().startswith("save") and key.casefold().endswith("as")}
            outputs = {_resolved_path(name, job["path"]) for name in bindings}
            inputs = {k: v for k, v in given.items() if _resolved_path(k, job["path"]) not in outputs}
            # The alone job's own portfolio run records refusals, so missed trades get their real reason.
            result = run_rts(job["path"], source_text=job["execution_text"], data=job.get("data"),
                             engine_options=job.get("engine_options"),
                             _loaded_data=_WORKER_DATA if _loaded_data is None else _loaded_data,
                             output_dir=folder, file_bindings={**inputs, **bindings},
                             include_refused_entries=job.get("unit", {}).get("kind") == "portfolio",
                             holdout_start=job.get("holdout_start"), trial_log=False,  # its caller counts it
                             _costs=job.get("costs") or {}, _book=job.get("book"))
        portfolio = next((r for r in result.results if r.get("strategy_name") == "PORTFOLIO"), result.results[0])
        model = _rts_result_model(job["variant_id"], job["path"], result.results)
        daily_result = portfolio
        if portfolio.get("is_intraday"):
            from photontest.metrics.intraday_aggregation import aggregate_results_to_daily
            daily_result = aggregate_results_to_daily(portfolio)
        dates = calendar_dates(daily_result.get("daily_dates", daily_result["bar_dates"]))
        daily = pd.Series(daily_result["equity_curve"], index=dates).groupby(dates.normalize()).last()
        trades = []
        for trade in model.trades:
            normalized = {**trade, "strategy_name": trade.get("strategy", trade.get("strategy_name"))}
            for key in ("entry_date", "exit_date"):  # with a time of day, as the entries of a report name them
                if normalized.get(key) is not None:
                    normalized[key] = pd.Timestamp(normalized[key]).isoformat()
            trades.append(normalized)
        model.trades = trades
        row.update(status="completed", metrics=model.portfolio_metrics,
                   core_path=portfolio.get("core_path", "python"), core_fallback=portfolio.get("core_fallback"),
                   equity={"dates": [d.date().isoformat() for d in daily.index], "values": daily.tolist(),
                           "returns": daily_returns(portfolio).tolist()},
                   trades=trades, data_used=result.data_used, result_model=model.to_dict(),
                   resolved_source_sha256=_source_hash(job.get("files") or
                       _snapshot(job["path"], job["execution_text"])[3]))
        if job.get("unit", {}).get("kind") == "portfolio":
            row["refused_entries"] = result.refused_entries or []
        if note := (getattr(result, "trial_log", None) or {}).get("holdout_note"):
            row["holdout_note"] = note
        if "costs" in job:  # a job of research.robust
            from photontest.research.robust import run_facts
            row["facts"] = run_facts(result.results, fills=bool(job.get("fills")))
            return row
    except Exception as exc:
        row.update(status="failed", error=str(exc))
    row["duration_ms"] = int((time.monotonic() - started) * 1000)
    # Normalize engine numpy scalars/timestamps for process transport and API JSON in one pass
    # (avoids allocating a giant intermediate JSON string for large trade logs).
    return _json_safe(row)


def _json_safe(value):
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {(k if isinstance(k, str) else str(k)): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item") and getattr(value, "ndim", 0) == 0:
        return _json_safe(value.item())
    return str(value)


def _source_hash(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode("utf-8")).hexdigest()


def reusable_data_used(script, *, source_text=None, data=None, engine_options=None):
    """Return data_used only when it covers one local input, otherwise rerun."""
    from photontest.rts_import import _PATH_FIELDS
    from photontest.rts_check import script_default_data
    from photontest.realtest_execution import _rts_data_spec, _rts_data_used, _rts_default_data_used, prepare, select_import_csv_recipe
    from photontest.app_services.adapters.photontest_adapter import load_data

    path, parsed, index, _ = _snapshot(script, source_text)
    default = script_default_data(parsed, data)
    holdout_start = script_holdout(path, index, parsed, default)
    config, notes, _ = prepare(path, parsed, index, data=default, engine_options=engine_options, holdout_start=holdout_start)
    if config.get("datasets"):
        return None  # StoreValue and Prices: rows have no stored-data identity yet: a catalog correction must rerun
    spec = _rts_data_spec(config, engine_options)
    if (not os.path.isfile(spec.data_source) or spec.engine_options.get("tf_data")
            or any(item.key in {"datavaluefile", "feeslist"} for item in index.entries)):
        return None
    recipe = select_import_csv_recipe(config, source_path=path, data_path=config["data_source"])
    # data_used tracks the primary file only. Additional folders/lists/metadata
    # cannot establish unchanged inputs, so use the ordinary portfolio rerun.
    other_inputs = _PATH_FIELDS - {"csvfile", "datafile", "saveas"}
    if any(str(key).casefold() in other_inputs and value for key, value in recipe.items()):
        return None
    return _rts_data_used(config, load_data(spec, holdout_start=holdout_start), _rts_default_data_used(notes, default))


def _summary_row(row):
    # Child runs own full results and refusal evidence; aggregates need only summaries.
    return {key: value for key, value in row.items()
            if key not in {"result_model", "refused_entries"}}


_SHORTHAND = re.compile(r"(?<![\w.$@])(?:MA|EMA|RSI|ATR|ROC|ADX|CCI)(\d+)(?![\w.(])", re.I)
_REPORT_SECTIONS = frozenset({"graphs", "results", "scan", "charts", "notes", "optimizesettings", "scansettings",
                              "orderssettings"})
_LITERAL_OR_NUMBER = re.compile(r"""("[^"]*"|'[^']*')|((?:(?<=[=<>(,*/+\-:^])|^)-)?(?<![\w.$?@#])(?:\d+\.?\d*|\.\d+)"""
                                r"(?:e[+-]?\d+)?(?![\w.])", re.I)
# Engine options that choose how a run is computed or what it also records, never what it trades.
_SAME_RESULT_OPTIONS = frozenset({"core", "bar_core", "engine", "include_refused_entries", "include_pnl_attribution",
                                  "include_allocator_debug", "return_portfolio", "account_ledger_audit"})


def _file_names(value):
    """``value`` with every path cut to its file name: moving a file is no other data."""
    if isinstance(value, dict):
        return {str(key): _file_names(item) for key, item in value.items()}
    return re.split(r"[\\/]", str(value).strip().strip('"'))[-1].casefold() if isinstance(value, (str, os.PathLike)) else value


def ensemble_axes(authored):
    """The Parameters (lowercase) whose whole list an Ensemble of the script runs."""
    return {str(name).casefold() for ensemble in authored.ensembles for name, _ in ensemble.axes}


def research_identity(index, authored, *, data=None, bindings=None, engine_options=None):
    """What a run tries: its ``family``, and the parts ``setup_hash`` turns into one distinct setup.

    The family is the script's rules (Includes expanded; without comments, report sections, output names and the
    script's own path) with every number, date and Parameters list blanked, plus the data by file name. A new name, a
    comment or fresh prices keep it; a changed rule starts another. The setup adds the numbers, each Parameter's value (its
    whole list when an Ensemble runs every value), the dates, where each file binding leads and the engine options that can change a result, so Test, Optimize, a sweep and a
    walk-forward that run one setup name it the same."""
    from photontest.research.trial_registry import strategy_hash
    from photontest.rts_import import _PATH_FIELDS, RTS_SETTINGS_POLICY, _parse_rt_parameter_values

    ignored = {name.casefold() for name, (status, _) in RTS_SETTINGS_POLICY.items() if status == "ignored"}
    paths = {name.casefold() for name in _PATH_FIELDS}
    whole = ensemble_axes(authored)
    rules, numbers, parameters = [], [], {}
    for entry in index.entries:
        if entry.section in _REPORT_SECTIONS or entry.section in {"settings", "testsettings"} and entry.key in ignored:
            continue
        value = "" if entry.key is None else index.value_text(entry)
        blank = value
        if entry.section == "parameters" and entry.key is not None:
            try:
                parameters[entry.key] = value if entry.key in whole else float(_parse_rt_parameter_values(value, expand=False)[1])
            except ValueError:
                parameters[entry.key] = value
            blank = value = ""
        elif entry.key in {"startdate", "enddate"}:
            blank = ""
        elif entry.key in paths:
            blank = value = _file_names(value)
        else:
            value = re.sub(r"\s*([^\w\s$#@.?\"'])\s*", r"\1", value)
            blank = _LITERAL_OR_NUMBER.sub(lambda found: found[1] or "0", value)
            value = _LITERAL_OR_NUMBER.sub(lambda found: found[1] or repr(float(found[0])), value)
        rules.append((entry.section, entry.name, entry.key, blank.casefold()))
        numbers.append(value.casefold())
    source = {key: value for key, value in data.items() if key != "origin"} if isinstance(data, dict) else data
    return {"family": "v2:" + strategy_hash([rules, _file_names(source)]), "numbers": numbers, "parameters": parameters,
            "bindings": {str(key): str(Path(value).expanduser().resolve()) for key, value in (bindings or {}).items()},
            "options": {key: value for key, value in (engine_options or {}).items()
                        if value is not None and key not in _SAME_RESULT_OPTIONS}}


def setup_hash(identity, *, parameters=None, **extra):
    """One distinct setup of ``identity``'s family: with ``parameters`` in place of the script's own values, and the
    window, strategy or symbol (``extra``) an Optimize splits by."""
    from photontest.research.trial_registry import strategy_hash
    values = {**identity["parameters"], **{str(name).casefold(): float(value) for name, value in (parameters or {}).items()}}
    return strategy_hash([identity["family"], identity["numbers"], values, identity["bindings"], identity["options"],
                          {key: value for key, value in extra.items() if value}])


def book_family(script, source_text=None, data=None, file_bindings=None):
    """The family of a whole script, for runs of a part of it: they belong to its project."""
    from photontest.rts_check import script_default_data
    _, authored, index, _ = _snapshot(script, source_text, file_bindings)
    return research_identity(index, authored, data=script_default_data(authored, data))["family"]


def script_holdout(path, index, authored, data, start=None, book=None):
    """The first day a run of this script must leave out (``holdout.project_holdout``), or None; ``start`` cuts it earlier."""
    from photontest.realtest_execution import _rts_trial_start
    from photontest.research.holdout import project_holdout
    return project_holdout(_rts_trial_start(index, authored, path, False, data=data, book=book)["keys"], start=start, keep=False)["start"]


def log_jobs(jobs, rows, trial_log=None):
    """Count jobs in the family of the first one's script once they ran: every one was tried, those with a result finished. The counts, and
    ``count_note`` when there is something to say (they could not be counted)."""
    from photontest.realtest_execution import _rts_input_bindings, _rts_trial_start
    from photontest.research.tries import log_tries
    from photontest.rts_check import script_default_data
    setups, start = [], None
    for job in jobs:
        _, authored, index, _ = _snapshot(job["path"], job["execution_text"], job.get("file_bindings"))
        own = _rts_trial_start(index, authored, job["path"], trial_log, data=script_default_data(authored, job.get("data")),
                               bindings=_rts_input_bindings(authored, job.get("file_bindings")),
                               engine_options=job.get("engine_options"), book=job.get("book"))
        start = start or own
        setups.append(setup_hash(own, end=job.get("holdout_start")))
    if start is None or start["path"] is None:
        return {}
    finished = {setup: {"sharpe": (row.get("metrics") or {}).get("Sharpe"), "first_day": row["equity"]["dates"][0],
                        "last_day": row["equity"]["dates"][-1]} for setup, row in zip(setups, rows)
                if row["status"] == "completed" and row["equity"]["dates"]}
    counts, note = log_tries(start["path"], start["family"], setups, finished, keys=start["keys"], wait=True,
                             last_day=max((line["last_day"] for line in finished.values()), default=""))
    return {**({"registry_key": start["family"], **counts} if counts else {}), **({"count_note": note} if note else {})}


def summarize_sweep(plan, rows):
    import numpy as np
    import pandas as pd

    good = [r for r in rows if r["status"] == "completed"]
    fan = {"dates": [], "percentiles": {}}
    if good and plan["mode"] == "random":
        frame = pd.concat([pd.Series(r["equity"]["values"], index=r["equity"]["dates"]) for r in good], axis=1)
        frame = frame.dropna()  # Never extrapolate a variant outside its own data window.
        fan = {"dates": frame.index.tolist(), "percentiles": {
            str(q): np.percentile(frame.to_numpy(), q, axis=1).tolist() for q in (5, 25, 50, 75, 95)}}
    baseline = {r["name"]: r["value"] for r in plan["numbers"]}
    curves = {name: [{"value": r["numbers"][name], "variant_id": r["variant_id"], "metrics": r["metrics"]}
                     for r in good if all(r["numbers"][other] == baseline[other] for other in plan["selected"] if other != name)]
              for name in plan["selected"]}
    grid = [{"x": r["numbers"][plan["selected"][0]], "y": r["numbers"][plan["selected"][1]],
             "variant_id": r["variant_id"], "metrics": r["metrics"]} for r in good] if len(plan["selected"]) == 2 else []
    return {"variants": [_summary_row(r) for r in rows], "equity_fan": fan, "number_curves": curves, "grid": grid}


def _shared_sweep_data(jobs):
    """Load once only when every variant describes the same managed load.

    Data-free imports resolve parameter-dependent stock bindings without reading
    the panel for every preflight. Ordinary imports still resolve each run's
    window and validation; Funding and DataValueFile formulas remain per variant.
    """
    from photontest.rts_check import script_default_data
    from photontest.realtest_execution import _rts_data_spec, prepare
    from photontest.app_services.adapters.photontest_adapter import load_data

    if len(jobs) < 2:
        return None
    identity = None
    first = None
    try:
        for job in jobs:
            path, authored, index, _ = _snapshot(job['path'], job['execution_text'], job.get('file_bindings'))
            default = script_default_data(authored, job.get('data'))
            config, _, _ = prepare(path, authored, index, data=default, bindings=job.get('file_bindings'),
                                   engine_options=job.get('engine_options'), read_bars=False)
            options = {**(config.get('engine_options') or {}), **(job.get('engine_options') or {})}
            # These expressions are evaluated after managed loading. Resolved
            # stock/event/rate bindings and every loader option remain in the key.
            for key in ('library', 'parameters', 'data_definitions', 'stats_groups'):
                options.pop(key, None)
            source = config.get('realtest_source') or {}
            key = json.dumps({
                'source': config['data_source'], 'start': config.get('start_date'),
                'end': config.get('end_date'), 'options': options,
                'imports': {k: source.get(k) for k in ('import_settings', 'import_sources',
                                                      'execution_settings', 'data_value_files')},
                'roll_cost': any(s.get('roll_cost') is not None and str(s['roll_cost']).strip()
                                 for s in config['strategies']),
                'datasets': config.get('datasets'),  # the StoreValue columns and Prices: dataset bound below
                'holdout_start': job.get('holdout_start'),
            }, sort_keys=True)
            if identity is not None and key != identity:
                return None
            identity = key
            if first is None:
                first = (path, authored, index, default, job,
                         script_holdout(path, index, authored, default, job.get('holdout_start'), job.get('book')))
        path, authored, index, default, job, holdout_start = first
        config, _, _ = prepare(path, authored, index, data=default, bindings=job.get('file_bindings'),
                               engine_options=job.get('engine_options'), holdout_start=holdout_start)
        return load_data(_rts_data_spec(config, job.get('engine_options')), holdout_start=holdout_start)
    except (OSError, ValueError, TypeError):
        # Preserve per-trial refusals and partial failures on the ordinary path.
        return None


def _initialize_variant_worker(data, workers):
    from photontest_bootstrap import initialize_research_worker
    initialize_research_worker(workers)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is the caller's: a worker ends its run and stops quietly
    global _WORKER_DATA
    _WORKER_DATA = data


def execute_plan(plan, *, registry_path=None, on_result=None, cancelled=None):
    stamp = {}
    rows = []
    # Bounded batches also let Desk cancellation stop future submissions.
    workers = plan["workers"]
    from photontest.research.optimizer import _parent_spawn_environment
    shared_data = plan["frame"] if "frame" in plan else None if cancelled and cancelled() else _shared_sweep_data(plan['jobs'])
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_initialize_variant_worker, initargs=(shared_data, workers)) if workers > 1 else None
    try:
        for start in range(0, len(plan["jobs"]), workers):
            if cancelled and cancelled():
                break
            jobs = plan["jobs"][start:start + workers]
            if pool:
                with _parent_spawn_environment():
                    results = pool.map(run_variant, jobs)
            else:
                results = map(partial(run_variant, _loaded_data=shared_data), jobs)
            for row in results:
                if on_result:
                    on_result(row)
                # Full curves/models belong to the callback's child-run store;
                # sweep summaries never return them. Keep refusal evidence for Alone.
                rows.append({k: v for k, v in row.items() if k != 'result_model'})
    finally:
        if pool:
            pool.shutdown()
        if plan["kind"] == "script":
            stamp = log_jobs(plan["jobs"][:len(rows)], rows, registry_path)
    if plan["kind"] == "rows":
        return rows
    cut = {"holdout_note": note} if (note := next((row["holdout_note"] for row in rows if "holdout_note" in row), None)) else {}
    if plan["kind"] == "alone":
        return {**cut, **summarize_alone(plan, rows)}
    return {**cut, **summarize_sweep(plan, rows), **stamp, "seed": plan["seed"]}


def sweep_script(script, numbers=None, *, registry_path=None, **kwargs):
    return execute_plan(prepare_sweep(script, numbers, **kwargs), registry_path=registry_path)


def prepare_alone(script, *, source_text=None, workers=1, data=None, portfolio=None, refused_entries=None,
                  engine_options=None, include_portfolio=True, only=None, file_bindings=None, holdout_start=None):
    """A plan that runs each Strategy and StatsGroup alone, after the whole portfolio (``include_portfolio``).

    ``only`` names the units to run instead, in that order: Strategy blocks, or Templates, which run as their own
    baseline (``Strategy: <name>`` with ``Using: <name>`` written into the book without its other strategies, where
    the engine applies the groups without ``Using`` to it as to any hand-written strategy); another name is a
    ValueError listing the valid ones.
    ``file_bindings`` and ``holdout_start`` go to every job's ``run_rts`` as they go to ``photontest -test``.
    In a script with Learn trade targets (``TradeWon``, ``TradeRet``) every unit job's ``engine_options`` also hold
    ``learn_first_pass_source``, the full script's text: ``run_rts`` runs each primary's first pass as the full
    script defines it (the primary, its groups and the run options), so leaving out strategies or groups never
    changes the labels.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= 4:
        raise ValueError("workers must be an integer between 1 and 4")
    path, parsed, index, files = _snapshot(script, source_text, file_bindings)
    names, groups = _strategy_groups(parsed)
    if only is None:
        # Only Combined takes every strategy without Using; another such group holds none (rts_import._resolve_stats_group_members).
        held = {g.name for g in parsed.stats_groups if g.members or g.name.casefold() == "combined"}
        units = [("strategy", name, [name]) for name in names] + [("statsgroup", name, members) for name, members in groups.items()
                                                                  if members and name in held]
    else:
        units = _named_units(parsed, names, only)
    shared = {"data": data, "engine_options": engine_options, "book": book_family(path, source_text, data, file_bindings),
              **{key: value for key, value in (("file_bindings", file_bindings), ("holdout_start", holdout_start))
                 if value}}
    jobs = []
    if portfolio is None and include_portfolio:
        jobs.append({"variant_id": "portfolio", "numbers": {}, "unit": {"kind": "portfolio", "name": "Portfolio"},
                     "path": str(path), "source_text": files[str(path)], "files": files,
                     "execution_text": parsed.effective_source, **shared})
    primaries = _trade_primaries(parsed)
    unit_shared = {**shared, "engine_options": {**(engine_options or {}),
                                                "learn_first_pass_source": parsed.effective_source}} \
        if primaries else shared
    for kind, name, members in units:
        if kind == "template":
            # The baseline is the hand-written Strategy: <name> / Using: <name> in the book without its other
            # strategies. A group that lists its members takes none of them and goes; a group without Using stays as
            # written, and the engine decides whether it takes the baseline (Combined does, a StatsGroup does not).
            lines = [*_strategy_subset(index, parsed, {g.name: [] for g in parsed.stats_groups}, [],
                                       primaries=primaries), f"Strategy: {name}", f"    Using: {name}"]
        else:
            lines = _strategy_subset(index, parsed, groups, members, primaries=primaries)
        jobs.append({"variant_id": str(len(jobs) + 1), "numbers": {}, "unit": {"kind": kind, "name": name},
                     "path": str(path), "execution_text": "\n".join(lines), **unit_shared,
                     # As the book's trades name them: an Ensemble block trades as its copies.
                     "strategies": [s.name for s in parsed.strategies
                                    if (s.ensemble.block if s.ensemble is not None else s.name) in members]})
    return {"kind": "alone", "workers": workers, "jobs": jobs, "portfolio": portfolio,
            "files": files, "resolved_source_sha256": _source_hash(files),
            "refused_entries": refused_entries or []}


def _named_units(parsed, names, only):
    """(kind, name, members) for each name in ``only``: a Strategy block, else a Template (no members)."""
    strategies = {name.casefold(): name for name in names}
    templates = {template.name.strip().casefold(): template.name.strip() for template in parsed.templates}
    units = []
    for wanted in only:
        key = str(wanted).strip().casefold()
        if key in strategies:
            units.append(("strategy", strategies[key], [strategies[key]]))
        elif key in templates:
            units.append(("template", templates[key], []))
        else:
            valid = ", ".join([*names, *templates.values()])
            raise ValueError(f"{str(wanted).strip()!r} is not a Strategy or Template of the script; valid names: "
                             f"{valid}")
    return units


def _strategy_groups(parsed):
    """Non-benchmark Strategy names and each StatsGroup's member strategies.

    These are authored block names: the copies of an Ensemble block (B26) count as their block, and the
    StatsGroup that holds an ensemble's copies is not a separate group.
    """
    if not parsed.ensembles:
        names = [s.name for s in parsed.strategies if not s.is_benchmark]
        return names, {g.name: [n for n in names if any(m.casefold() in {"all", n.casefold()}
                                                        for m in (g.members or ["ALL"]))]
                       for g in parsed.stats_groups}
    blocks = {ensemble.block.casefold() for ensemble in parsed.ensembles}
    block = {s.name: s.ensemble.block if s.ensemble is not None else s.name for s in parsed.strategies}
    names = list(dict.fromkeys(block[s.name] for s in parsed.strategies if not s.is_benchmark))
    copies = [s.name for s in parsed.strategies if not s.is_benchmark]
    groups = {g.name: list(dict.fromkeys(
                  block[n] for n in copies if any(m.casefold() in {"all", n.casefold()} for m in (g.members or ["ALL"]))))
              for g in parsed.stats_groups if g.name.casefold() not in blocks}
    return names, groups


_TRADE_TARGET = re.compile(r"(?<![\w.$?@#])Trade(?:Won|Ret)\s*\(\s*([A-Za-z_][\w.]*)\s*\)", re.I)


def _trade_primaries(parsed):
    """Casefolded names the Learn trade targets (``TradeWon(name)``, ``TradeRet(name)``) of the script name."""
    return {match.group(1).casefold() for text in dict(getattr(parsed, "learns", None) or {}).values()
            for match in _TRADE_TARGET.finditer(str(text))}


def _strategy_subset(index, parsed, groups, members, lines=None, primaries=()):
    """Effective source lines keeping only the Strategy/Benchmark blocks named in ``members``.

    StatsGroup and Combined blocks with a ``Using`` get a ``Using`` list of their kept members; a group
    left without members is removed. A block without ``Using`` stays as written: the engine decides which
    strategies it takes (Combined all of them, a StatsGroup none). ``lines`` is an edited copy of ``index.lines``
    with the same line numbering. A Strategy block left out whose name is in ``primaries`` (a Learn trade target's
    primary) stays as a ``Template`` block, so the Learn still finds its primary without it trading in the run; when
    a Template of that name already exists (``Strategy: Base`` with ``Using: Base``), that Template stands for it.
    The first pass itself comes from the full script (``prepare_alone``).
    """
    lines = index.lines if lines is None else lines
    headers = [e for e in index.entries if e.key is None]
    wanted = {n.casefold() for n in members}
    templates = {template.name.strip().casefold() for template in parsed.templates}
    chunks = []
    for i, header in enumerate(headers):
        end = headers[i + 1].start if i + 1 < len(headers) else len(lines)
        if header.section == "strategy" and header.name not in wanted and header.name in primaries:
            if header.name not in templates:
                chunks.append(re.sub(r"^(\s*)Strategy(\s*):", r"\1Template\2:", lines[header.start], count=1,
                                     flags=re.I))
                chunks.extend(lines[header.start + 1:end])
            continue
        if header.section in {"strategy", "benchmark"} and header.name not in wanted:
            continue
        if header.section in {"statsgroup", "combined"}:
            if not any(item.key == "using" and header.start < item.start < end for item in index.entries):
                chunks.extend(lines[header.start:end])
                continue
            matching = next((g for g in parsed.stats_groups if g.name.casefold() == (header.name or "combined")), None)
            kept = [m for m in members if matching and m in groups[matching.name]]
            if not kept:
                continue
            # Replace the complete indexed item, including membership continuations.
            removed = {line for item in index.entries
                       if item.key == "using" and header.start < item.start < end
                       for line in range(item.start, item.end + 1)}
            block = [lines[line] for line in range(header.start, end) if line not in removed]
            block.insert(1, "    Using: " + ", ".join(kept))
            chunks.extend(block)
        else:
            chunks.extend(lines[header.start:end])
    return chunks


def variant_source(script, *, params=None, keep=None, drop=None, source_text=None, file_bindings=None):
    """Effective script text with Parameters set by name and a subset of Strategy blocks.

    ``params`` maps ``Parameters:`` names (case-insensitive) to numbers. Setting a
    parameter replaces its whole value, so an authored range (``5 to 10 step 1``) or
    expression becomes that scalar. A parameter in a ``Namespace`` (a sleeve file of a
    book) takes its qualified name, such as ``dip.Size``. ``keep`` or ``drop`` (not both) name the Strategy
    blocks to leave or remove; StatsGroup ``Using`` lists are pruned to the kept
    strategies and a group left empty is removed. Benchmarks always stay. Unknown
    names raise ``KeyError`` listing the valid ones.

    The result is the expanded source (Include files inlined, comments blanked), so a
    parameter defined in an included file changes too; the files on disk are never
    written. Run it with ``run_rts(script, source_text=...)`` or use ``run_script``.
    """
    from photontest.rts_import import _RX_KEYVAL

    if keep is not None and drop is not None:
        raise ValueError("Pass keep or drop, not both")
    path, parsed, index, _ = _snapshot(script, source_text, file_bindings)
    lines = list(index.lines)
    entries = {}
    for entry in index.entries:
        if entry.section == "parameters" and entry.key is not None:
            entries.setdefault(entry.key, []).append(entry)
    for name, value in (params or {}).items():
        found = entries.get(str(name).casefold())
        if not found:
            qualified = sorted(_RX_KEYVAL.match(index.lines[group[0].start]).group(1) for key, group in entries.items()
                               if key.endswith("." + str(name).casefold()))
            if qualified:
                raise KeyError(f"Unknown parameter {name!r}; it is in a Namespace, use one of: {qualified}")
            valid = sorted({_RX_KEYVAL.match(index.lines[e.start]).group(1) for group in entries.values() for e in group})
            raise KeyError(f"Unknown parameter {name!r}; valid names: {valid}")
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"Parameter {name!r} must be a finite number")
        rendered = str(int(value)) if float(value).is_integer() else repr(float(value))
        for entry in found:  # every definition, so the effective value is the new one
            chars = index._value_chars(entry)
            (first, start), (last, end) = chars[0][1], chars[-1][1]
            tail = lines[last][end + 1:]
            for line in range(first + 1, last + 1):
                lines[line] = ""  # keep line numbering for the strategy subset
            lines[first] = lines[first][:start] + rendered + tail
    if keep is None and drop is None:
        return "\n".join(lines) + "\n"
    names, groups = _strategy_groups(parsed)
    lookup = {n.casefold(): n for n in names}
    chosen = list(keep if keep is not None else drop)
    unknown = [n for n in chosen if str(n).casefold() not in lookup]
    copies = {s.name.casefold(): s.ensemble.block for s in parsed.strategies if s.ensemble is not None}
    if unknown and str(unknown[0]).casefold() in copies:
        raise KeyError(f"{unknown[0]!r} is a copy of Ensemble block {copies[str(unknown[0]).casefold()]!r}; "
                       "keep or drop the whole block (set its Parameters to run fewer copies)")
    if unknown:
        raise KeyError(f"Unknown strategy {unknown[0]!r}; valid names: {names}")
    chosen = {str(n).casefold() for n in chosen}
    members = [n for n in names if (n.casefold() in chosen) == (keep is not None)]
    if not members:
        raise ValueError("No strategies left to run")
    benchmarks = [s.name for s in parsed.strategies if s.is_benchmark]
    return "\n".join(_strategy_subset(index, parsed, groups, members + benchmarks, lines)) + "\n"


def run_script(script, *, params=None, keep=None, drop=None, source_text=None, **run_rts_kwargs):
    """``run_rts`` on ``variant_source(...)``; returns the ``run_rts`` result."""
    from photontest.realtest_execution import run_rts

    text = variant_source(script, params=params, keep=keep, drop=drop, source_text=source_text)
    return run_rts(script, source_text=text, _book=book_family(
        script, source_text, run_rts_kwargs.get("data"), run_rts_kwargs.get("file_bindings")), **run_rts_kwargs)


def _trade_key(trade):
    import pandas as pd
    raw = trade.get("entry_date", trade.get("date", ""))
    try:
        stamp = pd.Timestamp(raw)
        date = stamp.date().isoformat() if stamp == stamp.normalize() else stamp.isoformat()
    except (ValueError, TypeError):
        date = str(raw)
    return (date, str(trade.get("symbol", "")), str(trade.get("strategy", trade.get("strategy_name", ""))))


def _entry_episodes(trades):
    """Fold partial exits until the full close; another close is a real reentry."""
    episodes, pending = [], {}
    for trade in trades:
        key = (_trade_key(trade), trade.get("side"), trade.get("entry_timestamp"))
        if key in pending:
            episode = pending[key]
            totals = {field: episode.get(field, 0) + trade.get(field, 0)
                      for field in ("shares", "qty_out", "pnl", "gross_pnl", "direct_costs",
                                    "entry_commission", "exit_commission", "funding_accrual",
                                    "pnl_incl_funding", "dividends", "roll_costs")
                      if field in episode or field in trade}
            episode.update(trade)
            episode.update(totals)
        else:
            episode = dict(trade)
            episodes.append(episode)
        if trade.get("partial"):
            pending[key] = episode
        else:
            pending.pop(key, None)
    return episodes


def _episode_key(trade):
    return (_trade_key(trade), trade.get("side"), trade.get("entry_timestamp"))


def summarize_alone(plan, rows):
    units = [{key: value for key, value in _summary_row(r).items() if key != "trades"} for r in rows]
    portfolio = plan.get("portfolio") or next((r for r in rows if r["unit"]["kind"] == "portfolio"), None)
    if not portfolio or portfolio.get("status") != "completed":
        return {"units": units, "missed_trades": [], "error": "Portfolio run unavailable; missed trades cannot be determined"}
    strategies = {job["variant_id"]: job["strategies"] for job in plan.get("jobs", []) if "strategies" in job}
    for unit in units:
        if (names := strategies.get(unit.get("variant_id"))) is not None:  # counted here: the units leave without trades
            pnl = [(t.get("pnl") if t.get("pnl_incl_funding") is None else t["pnl_incl_funding"]) or 0
                   for t in portfolio.get("trades", []) if t.get("strategy", t.get("strategy_name")) in names]
            unit["in_book"] = {"trades": len(pnl), "net_profit": sum(pnl)}
    evidence = plan["refused_entries"] or portfolio.get("refused_entries") or []
    truncated = any("truncated" in row for row in evidence)
    refusals = {_trade_key(r): r for r in evidence if "truncated" not in r}
    unmatched_reason = "refusal evidence truncated" if truncated else "earlier trades differed"
    missed = []
    for row in rows:
        if row.get("status") != "completed" or row["unit"]["kind"] == "portfolio":
            continue
        remaining = Counter(_episode_key(t) for t in _entry_episodes(portfolio.get("trades", [])))
        for trade in _entry_episodes(row["trades"]):
            key = _trade_key(trade)
            episode_key = _episode_key(trade)
            if remaining[episode_key]:
                remaining[episode_key] -= 1
                continue
            # W4-A date is the allocation/opportunity bar, matching entry_date.
            refusal = refusals.get(key)
            missed.append({"unit": row["unit"], **trade,
                           "reason": refusal.get("reason", refusal.get("cap_name", refusal.get("reason_code"))) if refusal else unmatched_reason,
                           "reason_code": refusal.get("reason_code") if refusal else None,
                           "cap_owner": refusal.get("cap_owner") if refusal else None})
    return {"units": units, "missed_trades": missed}


def alone(script, **kwargs):
    return execute_plan(prepare_alone(script, **kwargs))
