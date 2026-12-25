"""`photontest reference`: check that an install and its data reproduce a reference run.

``reference make SCRIPT --out PACK.json`` runs a RealTest script on the Rust core and writes a pack: the script and
data hashes, and the trades and metrics the run produced. ``reference check PACK.json`` verifies the hashes, runs
the same cases on ``core="rust_only"`` and judges them with practical limits (``reference_compare.py``): float noise
passes, and a real move fails with the metric or strategy that moved. With no pack it checks the shipped demo pack,
which needs no network and no data of your own.

check exit codes: 0 no material difference, 1 a metric or strategy moved, 2 a case could not run (for example the Rust
core is missing), 3 the script or data differ from the reference, so the results are not comparable.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import platform
import re
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Sequence

FORMAT = "photontest-reference/1"
SHIPPED_PACK = Path(__file__).resolve().parent / "reference_packs" / "demo.json"
TRADE_COLUMNS = ["strategy", "symbol", "side", "entry_date", "exit_date", "qty", "entry_price", "exit_price", "pnl"]
METRICS = ("NetProfit", "ROR", "MaxDD", "Sharpe", "Trades")
OF_ALLOCATION = ("The trades and the money are the same. Percentages of a strategy with a fixed Allocation are now measured on that "
                 "Allocation, no longer on the whole account. Make the pack again: photontest reference make SCRIPT --out PACK")
NOT_COMPARABLE = "your data/script differs from the reference, results are not comparable"
EXIT = {"pass": 0, "fail": 1, "could_not_run": 2, "not_comparable": 3}


class CouldNotRun(Exception):
    """A case cannot run here (missing Rust core, missing file, refused script)."""


class NotComparable(Exception):
    """The script or data of a case differ from the reference."""


# --- the built-in case: the Python API on the shipped demo data ------------------------------------------------

_BUILTIN_STRATEGY = {"name": "DemoDaily", "side": "long", "entry_setup": "C > MA(C, 3)",
                     "exit_rule": "bars_held >= 3", "max_positions": 1, "qty_type": "percent", "quantity": 0.8}
_BUILTIN_OPTIONS = {"engine": "photon", "timeframe": "1d", "core": "rust_only"}
# Each built-in case's strategy: the Python API daily case, and an event-timed target owner holding 50% overnight
# and 30% during the day after a Friday (examples/target_events_overnight_day.py).
_BUILTIN_STRATEGIES = {
    "python_api_daily": _BUILTIN_STRATEGY,
    "target_events_daily": {"name": "OvernightDay", "side": "long", "entry_setup": "", "exit_rule": "",
                            "position_mode": "target", "qty_type": "weight",
                            "target_events": {"next_open": "IIF(DayOfWeek == 5, 0.3, 0)", "this_close": "0.5"}},
    # a weights book sleeve (pt.weights) of photontest/examples/weight_book.py
    "weight_book_daily": {"weights": "photontest.examples.weight_book:DEMO_BOOK", "name": "DemoBook"},
    # its two leaves weighted by risk and rebalanced at the end of each week
    "weight_book_risk_weekly": {"weights": "photontest.examples.weight_book:RISK_BOOK", "name": "RiskBook"},
    # a book that trades at clock times on 5-minute bars, flat at 10:15
    "weight_book_times": {"weights": "photontest.examples.weight_book:TIMES_BOOK", "name": "TimesBook",
                          "options": {"timeframe": "5m", "calendar": "XNYS", "bar_label": "start"}},
    # a book that decides at the close and trades at the next open
    "weight_book_next_open": {"weights": "photontest.examples.weight_book:NEXT_OPEN_BOOK", "name": "NextOpenBook"},
    # a futures target book with roll costs and FuturesMargin on its own data (photontest/examples/futures_target.py)
    "target_futures_daily": {"futures": True},
    # whole scripts as parts of a weights book (photontest/examples/script_part.py): the twin trades like the script
    # alone; the blend adds it at half weight beside a leaf, under an interval cap
    "script_part_twin_daily": {"weights": "photontest.examples.script_part:TWIN_BOOK", "name": "Twin"},
    "script_part_blend_daily": {"weights": "photontest.examples.script_part:BLEND_BOOK", "name": "Blend"},
}


def _builtin_case(name: str) -> tuple[dict, dict, Any]:
    """A built-in case's strategy, options and data."""
    spec = _BUILTIN_STRATEGIES[name]
    if "futures" not in spec:
        options = {**_BUILTIN_OPTIONS, **spec.get("options", {})}
        return spec, options, _builtin_data(intraday=options["timeframe"] != "1d")
    from photontest.examples.futures_target import FUTURES_OPTIONS, FUTURES_TARGET, demo_futures

    return FUTURES_TARGET, {**_BUILTIN_OPTIONS, **FUTURES_OPTIONS}, demo_futures()


def _builtin_data(intraday: bool = False):
    from photontest.examples.research_journey import demo_data

    return demo_data(intraday=intraday)


def builtin_run(name: str) -> list[dict]:
    """Run a named built-in case: ``run_backtest_advanced_fast`` on the shipped demo data, ``core="rust_only"``."""
    if name not in _BUILTIN_STRATEGIES:
        raise CouldNotRun(f"unknown built-in case {name!r}")
    from photontest.advanced_strategy import AdvancedStrategy
    from photontest.engine_advanced_fast import run_backtest_advanced_fast

    spec, options, data = _builtin_case(name)
    if "weights" not in spec:
        result = run_backtest_advanced_fast(AdvancedStrategy(**spec), data, initial_capital=100_000.0,
                                            options=options)
        return result if isinstance(result, list) else [result]
    import importlib

    from photontest.tree import weights

    module, _, attr = spec["weights"].partition(":")
    sleeve = weights(spec["name"], getattr(importlib.import_module(module), attr))
    result = run_backtest_advanced_fast(sleeve, data, initial_capital=100_000.0, options=options)
    return result if isinstance(result, list) else [result]


def _builtin_data_entry(name: str = "python_api_daily") -> dict:
    text = _builtin_case(name)[2].reset_index().to_csv(index=False, lineterminator="\n").encode()
    source = ("photontest.examples.futures_target.demo_futures()" if "futures" in _BUILTIN_STRATEGIES[name]
              else "photontest.examples.research_journey.demo_data"
                   f"({'intraday=True' if 'options' in _BUILTIN_STRATEGIES[name] else ''})")
    return {"source": source, "path": None, "sha256": hashlib.sha256(text).hexdigest(), "size": len(text)}


# --- hashing and the canonical trade table ---------------------------------------------------------------------

TEXT_SUFFIXES = {".rts", ".csv", ".txt", ".json", ".tsv"}


def file_sha256(path: Path) -> str:
    """SHA-256 of a file. Text files hash with CRLF read as LF: a Windows checkout (git text=auto) is the same file."""
    digest = hashlib.sha256()
    text = Path(path).suffix.casefold() in TEXT_SUFFIXES
    carry = b""
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            if text:
                block = carry + block
                carry = b"\r" if block.endswith(b"\r") else b""
                block = (block[:-1] if carry else block).replace(b"\r\n", b"\n")
            digest.update(block)
    digest.update(carry)
    return digest.hexdigest()


def _number(value: Any) -> float | None:
    if value is None:
        return None
    value = float(value)
    return None if not math.isfinite(value) else round(value, 6) + 0.0  # + 0.0 turns -0.0 into 0.0


def _rows(results: list[dict]) -> list[dict]:
    """The result rows that own trades: the PORTFOLIO row repeats its strategies' trades."""
    from photontest.result_helpers import result_row_kind

    named = [row for row in results if result_row_kind(row) != "account"]
    return named or list(results)


def canonical_trades(results: list[dict]) -> list[list]:
    """Every trade as [strategy, symbol, side, entry_date, exit_date, qty, entry/exit price, pnl], sorted;
    floats rounded to 6 decimals, dates as ISO text."""
    import pandas as pd

    from photontest.result_helpers import trades_frame

    rows = []
    for result in _rows(results):
        frame = trades_frame(result)
        strategy = str(result.get("strategy_name") or result.get("name") or "")
        for trade in frame.to_dict("records"):
            dates = [pd.Timestamp(trade[key]).isoformat() if pd.notna(trade.get(key)) else ""
                     for key in ("entry_date", "exit_date")]
            rows.append([strategy, str(trade.get("symbol", "")), str(trade.get("side", "")), *dates,
                         _number(trade.get("shares")), _number(trade.get("entry_price")),
                         _number(trade.get("exit_price")), _number(trade.get("pnl"))])
    return sorted(rows, key=lambda row: [("" if value is None else str(value)) for value in row])


def _trades_sha256(trades: list[list]) -> str:
    return hashlib.sha256(json.dumps(trades, separators=(",", ":")).encode()).hexdigest()


def summarize(results: list[dict]) -> dict:
    """What a pack expects of a run: the trades, their hash, and each result row's final equity and metrics."""
    from photontest.metrics.reporting import calculate_stats

    # A target strategy is checked by its equity: without its closed positions, packs made earlier keep their trades.
    results = [{**row, "target": None} for row in results]
    trades = canonical_trades(results)
    metrics = {}
    for index, row in enumerate(results):
        name = str(row.get("strategy_name") or row.get("name") or index)
        values = {"final_equity": _number(row.get("final_equity"))}
        try:
            stats = calculate_stats(dict(row), metric_keys=METRICS)
            values.update({key: _number(stats[key]) for key in METRICS if key in stats})
        except Exception:  # a row without an equity curve has no metrics to compare
            pass
        metrics[name if name not in metrics else f"{name}#{index}"] = values
    return {"trade_count": len(trades), "trades_sha256": _trades_sha256(trades), "metrics": metrics,
            "trade_columns": TRADE_COLUMNS, "trades": trades}


def _core_paths(results: list[dict]) -> list[str]:
    return sorted({str(row.get("core_path")) for row in results})


# --- running a case --------------------------------------------------------------------------------------------

def _resolve(pack_dir: Path, path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else pack_dir / candidate


def _relative(path: Path, base: Path) -> str:
    """``path`` relative to ``base`` as forward-slash text (absolute only across Windows drives)."""
    try:
        return Path(os.path.relpath(path.expanduser().resolve(), base.resolve())).as_posix()
    except ValueError:
        return path.expanduser().resolve().as_posix()


def _inside(path: Path, base: Path) -> str | None:
    """``path`` relative to the pack folder when it lies inside it, else None: a pack never records the maker's
    own folder layout, so the checker passes --bind / --data for files kept elsewhere."""
    resolved = path.expanduser().resolve()
    return resolved.relative_to(base.resolve()).as_posix() if resolved.is_relative_to(base.resolve()) else None


_KEY_VALUE = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*:\s*(.+?)\s*$")


def _script_values(script: Path) -> list[tuple[str, str]]:
    """Each ``Key: value`` line of a script, the value without a trailing ``//`` comment and quotes."""
    values = []
    for line in script.read_text(encoding="utf-8", errors="replace").splitlines():
        match = _KEY_VALUE.match(line)
        if match:
            values.append((match.group(1), match.group(2).split(" //")[0].strip().strip('"')))
    return values


def _is_export(key: str) -> bool:
    return key.casefold().startswith("save") or key.casefold() == "ordersfile"


def _run_rts(script: Path, bindings: dict[str, str], data: str | None, *, whole: bool = False) -> tuple[list[dict], dict | None]:
    """Run a script's Test on ``rust_only``. Its own exports (SaveTradesAs, ...) go to a temporary folder that is
    deleted afterwards: a check never overwrites the files the script names. Days set aside stay out and are said; a check
    (``whole``) compares the pack's whole period, so it cannot run then."""
    from photontest.engine.rust.dispatch import CoreFallbackWarning, RustFallbackRefused
    from photontest.realtest_execution import _parse_rts_located, run_rts
    from photontest.rts_check import RtsRefusal

    with tempfile.TemporaryDirectory(prefix="photontest-reference-") as scratch:
        try:
            # The effective settings, so an export named by an Include is redirected too.
            fields = _parse_rts_located(script, mode="test", file_bindings=bindings,
                                        source_text=None)[0].source_model.execution_settings.raw_fields
            exports = {}
            for index, (key, value) in enumerate(fields.items()):
                target = str(value).strip('"')
                if _is_export(key) and key.casefold().endswith("as") and key.casefold() != "saveas" and target:
                    exports[target] = str(Path(scratch) / f"{index}_{Path(target.replace(chr(92), '/')).name or 'export'}")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", CoreFallbackWarning)
                result = run_rts(script, mode="test", file_bindings={**bindings, **exports} or None, data=data,
                                 output_dir=scratch, engine_options={"core": "rust_only"}, trial_log=False)
        except (RustFallbackRefused, RtsRefusal, FileNotFoundError) as exc:
            raise CouldNotRun(str(exc)) from exc
    if note := (result.trial_log or {}).get("holdout_note"):
        if whole:
            raise CouldNotRun(f"{note} A check compares the whole period of the pack.")
        print(note, file=sys.stderr)
    return list(result.results or []), result.data_used


def _rts_inputs(case: dict, pack_dir: Path, bind: dict[str, str], data: str | None
                ) -> tuple[Path, dict[str, str], str | None, list[dict]]:
    """The script, bindings and --data a check run uses, after checking every hash against the pack."""
    script = _resolve(pack_dir, case["script"])
    if not script.is_file():
        raise CouldNotRun(f"script not found: {script}")
    found = []
    if file_sha256(script) != case["script_sha256"]:
        found.append({"source": case["script"], "path": str(script), "expected": case["script_sha256"],
                      "actual": file_sha256(script)})
    bindings: dict[str, str] = {}
    run_data = None
    entries = []
    for entry in case["data"]:
        source = entry["source"]
        if entry.get("sha256") is None:  # a folder or nested include: the pack could not hash it
            entries.append({"source": source, "path": entry.get("path"), "sha256": None, "size": None})
            if entry.get("bound") and (source in bind or entry.get("path")):
                bindings[source] = str(Path(bind[source]).expanduser() if source in bind
                                       else _resolve(pack_dir, entry["path"]))
            continue
        if source == "--data":
            if not data and not entry.get("path"):
                raise CouldNotRun("this case reads a --data file: pass --data LOCAL")
            local = Path(data).expanduser() if data else _resolve(pack_dir, entry["path"])
            run_data = str(local)
        elif source in bind or entry.get("bound"):
            if source not in bind and not entry.get("path"):
                raise CouldNotRun(f"this case reads {source}: pass --bind {source}=LOCAL")
            local = Path(bind[source]).expanduser() if source in bind else _resolve(pack_dir, entry["path"])
            bindings[source] = str(local)
        else:  # the script's own path, resolved next to the script
            local = _resolve(script.parent, source)
        if not local.is_file():
            hint = "pass --data LOCAL" if source == "--data" else f"pass --bind {source}=LOCAL"
            raise CouldNotRun(f"data file not found for {source}: {local} ({hint})")
        actual = file_sha256(local)
        entries.append({"source": source, "path": str(local), "sha256": actual, "size": local.stat().st_size})
        if actual != entry["sha256"]:
            found.append({"source": source, "path": str(local), "expected": entry["sha256"], "actual": actual})
    for source, local in bind.items():  # bindings the pack does not hash still reach the run
        bindings.setdefault(source, local)
    if found:
        raise NotComparable(found)
    return script, bindings, run_data, entries


def _broken(case: dict) -> str | None:
    """Why a case's expected trades contradict themselves (an edited or damaged pack), or None."""
    expected = case.get("expected") or {}
    trades = expected.get("trades")
    if not isinstance(trades, list):
        return "the pack has no expected trades"
    if _trades_sha256(trades) != expected.get("trades_sha256") or len(trades) != expected.get("trade_count"):
        return "the pack's expected trades do not match its own trade digest/count: the pack is damaged or edited"
    return None


def run_case(case: dict, pack_dir: Path, bind: dict[str, str], data: str | None) -> tuple[dict, dict | None]:
    """Run one case and judge it with the practical limits. Returns the report and, when it ran, the fresh result."""
    from photontest.reference_compare import compare_results

    report = {"name": case["name"], "kind": case["kind"]}
    broken = _broken(case)
    if broken:
        report.update(status="could_not_run", message=f"broken pack: {broken}")
        return report, None
    try:
        if case["kind"] == "builtin":
            if case["builtin"] not in _BUILTIN_STRATEGIES:
                raise CouldNotRun(f"unknown built-in case {case['builtin']!r}")
            entry = _builtin_data_entry(case["builtin"])
            report["data"] = [entry]
            if entry["sha256"] != case["data"][0]["sha256"]:
                raise NotComparable([{"source": entry["source"], "expected": case["data"][0]["sha256"],
                                      "actual": entry["sha256"]}])
            from photontest.engine.rust.dispatch import RustFallbackRefused

            try:
                results = builtin_run(case["builtin"])
            except RustFallbackRefused as exc:
                raise CouldNotRun(str(exc)) from exc
        elif case["kind"] == "rts":
            script, bindings, run_data, report["data"] = _rts_inputs(case, pack_dir, bind, data)
            results, _ = _run_rts(script, bindings, run_data, whole=True)
        else:
            raise CouldNotRun(f"unknown case kind {case['kind']!r}")
        report["core_path"] = _core_paths(results)
        if report["core_path"] != ["rust"]:
            raise CouldNotRun(f"the run used core_path {report['core_path']}, not rust")
        actual = {"core_path": report["core_path"], **summarize(results)}
        report.update(compare_results(case["expected"], actual))
        before, after = ([row["final_equity"] for row in run["metrics"].values()] for run in (case["expected"], actual))
        same_money = len(before) == len(after) and all(math.isclose(a or 0.0, b or 0.0, rel_tol=1e-6) for a, b in zip(before, after))
        if (same_money and any(row.get("percent_base") == "allocation" for row in results)
                and {check["rule"] for check in report["checks"] if check["failed"]} == {"max absolute change"}):
            report["reason"] = OF_ALLOCATION
        return report, actual
    except NotComparable as exc:
        report.update(status="not_comparable", message=NOT_COMPARABLE, mismatched=exc.args[0])
    except CouldNotRun as exc:
        report.update(status="could_not_run", message=str(exc))
    except Exception as exc:  # an engine error is reported, not raised, so the other cases still run
        report.update(status="could_not_run", message=f"{type(exc).__name__}: {exc}")
    return report, None


def _environment() -> dict:
    import photontest
    from photontest.doctor import source_identity

    try:
        import photon_rust_core  # noqa: F401

        rust = True
    except ImportError:
        rust = False
    identity = source_identity()
    return {"photontest_version": photontest.__version__, "git_commit": identity["commit"],
            "git_dirty": identity["dirty"], "photon_rust_core": rust, "python": platform.python_version(),
            "platform": platform.platform()}


def check_pack(pack_path: Path, bind: dict[str, str], data: str | None) -> dict:
    pack = json.loads(pack_path.read_text(encoding="utf-8"))
    if pack.get("format") != FORMAT:
        raise ValueError(f"{pack_path} is not a {FORMAT} pack (format {pack.get('format')!r})")
    environment = _environment()
    if not pack.get("cases"):
        return {"status": "could_not_run", "exit_code": EXIT["could_not_run"], "pack": str(pack_path),
                "name": pack.get("name"), "created": pack.get("created"), "this_install": environment, "cases": [],
                "message": "the pack has no cases"}
    if not environment["photon_rust_core"]:
        cases = [{"name": case["name"], "kind": case["kind"], "status": "could_not_run",
                  "message": "the Rust core (photon_rust_core) is not installed; run photontest doctor"}
                 for case in pack["cases"]]
    else:
        cases = [run_case(case, pack_path.parent, bind, data)[0] for case in pack["cases"]]
    statuses = {case["status"] for case in cases}
    status = next((name for name in ("could_not_run", "not_comparable", "fail") if name in statuses), "pass")
    return {"status": status, "exit_code": EXIT[status], "pack": str(pack_path), "name": pack.get("name"),
            "created": pack.get("created"), "this_install": environment, "cases": cases}


# --- making a pack ---------------------------------------------------------------------------------------------

def script_named_files(script: Path) -> list[Path]:
    """Existing files and folders a script names in its own text (DataValueFile, Include, CSVFile, DataPath, ...).

    Each ``Key: value`` line's value, without a leading ``?scriptpath?`` and with backslashes as slashes, is
    resolved next to the script unless absolute. Paths that do not exist here (an unbound Windows path) and the
    script's exports (Save...As keys) are skipped.
    """
    found = []
    for key, value in _script_values(script):
        value = value.replace("\\", "/")
        if value.casefold().startswith("?scriptpath?"):
            value = value[len("?scriptpath?"):].lstrip("/")
        if not value or _is_export(key):
            continue
        path = Path(value).expanduser()
        path = path if path.is_absolute() else script.parent / path
        try:
            if path.exists() and path.resolve() != script.resolve() and path not in found:
                found.append(path)
        except OSError:  # a value that is no valid path here
            continue
    return found


def make_pack(out: Path, *, script: str | None, builtins: Sequence[str], bind: dict[str, str], data: str | None,
              name: str | None) -> dict:
    pack_dir = out.resolve().parent
    cases = []
    for builtin in builtins:
        results = builtin_run(builtin)
        spec, options, _ = _builtin_case(builtin)
        cases.append({"name": builtin, "kind": "builtin", "builtin": builtin, "data": [_builtin_data_entry(builtin)],
                      "options": {**options, "strategy": spec, "initial_capital": 100_000.0},
                      "expected": {"core_path": _core_paths(results), **summarize(results)}})
    if script:
        script_path = Path(script).expanduser().resolve()
        from photontest.data import yahoo_symbols

        results, data_used = _run_rts(script_path, bind, data)
        locals_ = [(Path(local).expanduser(), {"source": source, "path": _inside(Path(local), pack_dir), "bound": True})
                   for source, local in bind.items()]
        if yahoo_symbols((data_used or {}).get("source")):
            raise CouldNotRun("a reference pack needs prices that stay the same, and Yahoo changes past prices. Save them "
                              "to a file, photontest.data.load_saved_yahoo(['SPY', 'QQQ']).to_parquet('prices.parquet') "
                              "in Python, and make the pack with that file: --data for a script without Import, else "
                              "DataFile in Settings instead of the Import")
        if data and (data_used or {}).get("origin") != "script":  # a script's own source ignores --data
            locals_.append((Path(data).expanduser(), {"source": "--data", "path": _inside(Path(data), pack_dir)}))
        used = Path(str((data_used or {}).get("source") or ""))
        if used.is_file() and used.resolve() not in {local.resolve() for local, _ in locals_}:
            if (data_used or {}).get("origin") == "script":  # the script's own Import path
                locals_.append((used, {"source": _relative(used, script_path.parent)}))
            else:  # PHOTONTEST_DEFAULT_DATA or the default_data setting: a check passes it as --data
                locals_.append((used, {"source": "--data", "path": _inside(used, pack_dir)}))
        known = {local.resolve() for local, _ in locals_}
        for named in script_named_files(script_path):
            if named.resolve() not in known:
                known.add(named.resolve())
                locals_.append((named, {"source": _relative(named, script_path.parent)}))
        entries = []
        for local, entry in locals_:
            if local.is_file():
                entries.append({**entry, "sha256": file_sha256(local), "size": local.stat().st_size})
                nested = script_named_files(local) if local.suffix.casefold() == ".rts" else []
                if nested:  # an included script that names files itself: those are not followed
                    entries.append({"source": f"{entry['source']} (files it names)", "sha256": None, "size": None})
            elif local.exists():  # a folder (DataPath, a bound folder): the run reads it, the pack cannot hash it
                entries.append({**entry, "sha256": None, "size": None})
        for entry in entries:
            if entry["sha256"] is None:
                print(f"not hashed: {entry['source']}")
        cases.append({"name": script_path.name, "kind": "rts", "script": _relative(script_path, pack_dir),
                      "script_sha256": file_sha256(script_path), "data": entries,
                      "options": {"mode": "test", "core": "rust_only"},
                      "expected": {"core_path": _core_paths(results), **summarize(results)}})
    for case in cases:
        if case["expected"]["core_path"] != ["rust"]:
            raise CouldNotRun(f"{case['name']} ran on {case['expected']['core_path']}, not the Rust core")
    environment = _environment()
    pack = {"format": FORMAT, "name": name or out.stem,
            "created": {**environment, "date": datetime.date.today().isoformat()}, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(pack, indent=1) + "\n", encoding="utf-8")
    return pack


# --- command line ----------------------------------------------------------------------------------------------

def _bindings(values: Sequence[str]) -> dict[str, str]:
    bindings = {}
    for value in values:
        source, separator, local = value.partition("=")
        if not separator or not source or not local:
            raise ValueError(f"invalid --bind value {value!r}; expected SOURCE=LOCAL")
        bindings[source] = local
    return bindings


def _print_check(report: dict) -> None:
    created = report.get("created") or {}
    print(f"reference pack: {report['name']} ({report['pack']})")
    print(f"  made with photontest {created.get('photontest_version')}, commit "
          f"{(created.get('git_commit') or 'unknown')[:10]}, {created.get('platform')}, {created.get('date')}")
    install = report["this_install"]
    print(f"  this install: photontest {install['photontest_version']}, commit "
          f"{(install['git_commit'] or 'unknown')[:10]}{' (uncommitted changes)' if install['git_dirty'] else ''}, "
          f"python {install['python']}, {install['platform']}")
    for case in report["cases"]:
        label = {"pass": "PASS", "fail": "FAIL", "could_not_run": "ERROR", "not_comparable": "DIFFERENT"}[case["status"]]
        if case["status"] in {"pass", "fail"}:
            print(f"{label:<9} {case['name']}: core {','.join(case['core_path'])}, {case['new_trades']} trades "
                  f"(expected {case['old_trades']}), {case['match_rate']:.2%} matched")
        else:
            print(f"{label:<9} {case['name']}: {case['message']}")
        for entry in case.get("mismatched") or []:
            print(f"          {entry['source']}: sha256 {entry['actual'][:16]}, reference {entry['expected'][:16]}")
        for entry in case.get("data") or []:
            if entry["sha256"] is None:
                print(f"          not hashed: {entry['source']}")
            elif case["status"] != "not_comparable":
                print(f"          data {entry['source']}: sha256 {entry['sha256'][:16]}, {entry['size']} bytes")
        if case["status"] == "fail":
            from photontest.reference_compare import moved_lines

            print("\n".join(f"          {line}" for line in moved_lines(case)))
    if report.get("message"):
        print(f"ERROR     {report['message']}")
    counts = {status: sum(case["status"] == status for case in report["cases"]) for status in EXIT}
    print(f"reference: {counts['pass']} PASS, {counts['fail']} FAIL, {counts['not_comparable']} DIFFERENT, "
          f"{counts['could_not_run']} ERROR")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="photontest reference", description=__doc__.splitlines()[0].strip("`"))
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="run a reference pack's cases on the Rust core and judge them with practical limits")
    check.add_argument("pack", nargs="?", help="pack JSON (default: the shipped demo pack)")
    check.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                       help="use LOCAL for the script's data SOURCE; may be repeated")
    check.add_argument("--data", help="use this dataset where the pack used --data")
    check.add_argument("--json", action="store_true", help="emit the report as JSON")
    compare = commands.add_parser("compare", help="maintainers: like check, and --accept updates the accepted result")
    compare.add_argument("pack", help="pack JSON with the accepted result")
    compare.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                         help="use LOCAL for the script's data SOURCE; may be repeated")
    compare.add_argument("--data", help="use this dataset where the pack used --data")
    compare.add_argument("--accept", metavar="REASON", help="accept this run with a one-line reason")
    compare.add_argument("--json", action="store_true", help="emit the report as JSON")
    make = commands.add_parser("make", help="run a script on the Rust core and write a reference pack")
    make.add_argument("script", nargs="?", help="RealTest .rts script")
    make.add_argument("--out", required=True, help="pack JSON to write")
    make.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                      help="bind an RTS source path to a local file; may be repeated")
    make.add_argument("--data", help="dataset for a script without Import (CSV/Parquet path)")
    make.add_argument("--name", help="pack name (default: the file name)")
    make.add_argument("--builtin", action="append", default=[], choices=sorted(_BUILTIN_STRATEGIES),
                      help="also add a built-in case on the shipped demo data")
    parsed = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        bind = _bindings(parsed.bind)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if parsed.command == "make":
        if not parsed.script and not parsed.builtin:
            print("error: give a SCRIPT or --builtin NAME", file=sys.stderr)
            return 2
        try:
            pack = make_pack(Path(parsed.out), script=parsed.script, builtins=parsed.builtin, bind=bind,
                             data=parsed.data, name=parsed.name)
        except Exception as exc:  # the run's own error is the message
            print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        for case in pack["cases"]:
            expected = case["expected"]
            print(f"{case['name']}: {expected['trade_count']} trades, trades sha256 {expected['trades_sha256'][:16]}")
        print(f"wrote {parsed.out}")
        return 0
    pack_path = Path(parsed.pack).expanduser() if parsed.pack else SHIPPED_PACK
    if parsed.command == "compare":
        from photontest.reference_compare import run_compare

        return run_compare(pack_path, bind, parsed.data, accept=parsed.accept, as_json=parsed.json)
    try:
        report = check_pack(pack_path, bind, parsed.data)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: could not read the pack: {exc}", file=sys.stderr)
        return 2
    if parsed.json:
        print(json.dumps(report, indent=2))
    else:
        _print_check(report)
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
