"""Real-script census: import, data and execution path (compiled core or loop) of RealTest scripts.

Every discovered .rts file is accounted for as exactly one of

    import-refused   the normal importer (photontest.loader.load_raw) reports an error or raises
    missing-data     it imports, but a price file, DataValueFile or data column is not available
    execution-error  it imports and has data, but the run raises
    successful-core  the run completed and the compiled core ran its bars
    successful-loop  the run completed on the loop; the reason is the core's own (state.core_path)

Runs use the normal imported-RTS execution path (import_rts with explicit file bindings, the
shared DataValueFile alignment, run_backtest_advanced_fast); no reconciliation wrapper, no
synthetic data. The execution path is the value the driver stores in ``state.core_path``, taken
at ``bridge.run_core``; for a loop run the reasons are ``program.census`` (the core census context).

The same recorder is a pytest plugin for suite censuses (F1):
    PYTHONPATH=<repo>:<repo>/scripts CORE_CENSUS_OUT=core_census.json pytest -p real_script_census ...

Script census:
    python scripts/real_script_census.py --repository DIR --data NAME=PATH [--data ...] \
        [--default-price NAME] --out DIR [--data-start D --analysis-start D --analysis-end D]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

STATUSES = ("import-refused", "missing-data", "execution-error", "successful-core", "successful-loop")
_HEAVY_OPTIONS = ("library", "parameters", "data_definitions", "stats_groups", "sessions", "include_lists")


# ── core path recorder (shared with the pytest suite census) ────────────────────────────────


def normalize_reason(reason: str) -> str:
    """One label per kind of reason: drop the 'unsupported: ' prefix, the owner prefix and values."""
    reason = reason.replace("unsupported: ", "", 1)
    if not reason.startswith("("):
        reason = re.sub(r"^[^:]{1,60}: ", "", reason)
    return reason.split("=")[0].strip()[:100]


class CoreCensus:
    """Record every ``run_core`` call: its path (the value stored in state.core_path) and,
    when the loop runs instead, every core requirement the program misses."""

    def __init__(self, sidecar: Path | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._saved = None
        self._sidecar = sidecar  # written at each call, so a run that times out keeps its path

    def _wrap(self, real):
        from photontest.engine.core import program

        def run_core(loc, begin, stop):
            out = real(loc, begin, stop)
            call = {"path": out[1]}
            if out[1] != "core":
                try:
                    call["census"] = program.census(loc)
                except Exception as exc:  # noqa: BLE001 - recorded, not hidden
                    call["census"] = [f"(census error {type(exc).__name__}: {exc})"]
            self.calls.append(call)
            if self._sidecar is not None:
                self._sidecar.write_text(json.dumps(self.calls, default=str))
            return out

        return run_core

    def __enter__(self) -> "CoreCensus":
        import photontest.engine.core.bridge as bridge

        self._saved = bridge.run_core
        bridge.run_core = self._wrap(self._saved)
        return self

    def __exit__(self, *exc) -> None:
        import photontest.engine.core.bridge as bridge

        bridge.run_core = self._saved

    def path(self) -> str:
        if not self.calls:
            return "(core not attempted: run_core was not called)"
        return next((c["path"] for c in self.calls if c["path"] != "core"), "core")


_suite: dict[str, Any] = {}


def pytest_configure(config) -> None:  # pragma: no cover - plugin hook
    census = CoreCensus().__enter__()
    _suite.update(census=census, file="?", first=collections.Counter(), all=collections.Counter(),
                  sets=collections.Counter(), by_file=collections.defaultdict(collections.Counter),
                  seen=0)


def pytest_runtest_setup(item) -> None:  # pragma: no cover - plugin hook
    census = _suite["census"]
    for call in census.calls[_suite["seen"]:]:
        _tally_suite_call(call)
    _suite["seen"] = len(census.calls)
    _suite["file"] = item.nodeid.split("::")[0]


def _tally_suite_call(call: dict[str, Any]) -> None:
    if call["path"] == "core":
        return
    first = normalize_reason(call["path"])
    _suite["first"][first] += 1
    _suite["by_file"][_suite["file"]][first] += 1
    reasons = {normalize_reason(r) for r in call.get("census") or []}
    _suite["all"].update(reasons)
    _suite["sets"][" | ".join(sorted(reasons))] += 1


def pytest_sessionfinish(session, exitstatus) -> None:  # pragma: no cover - plugin hook
    census = _suite["census"]
    for call in census.calls[_suite["seen"]:]:
        _tally_suite_call(call)
    census.__exit__(None, None, None)
    total = len(census.calls)
    core = sum(c["path"] == "core" for c in census.calls)
    with open(os.environ.get("CORE_CENSUS_OUT", "core_census.json"), "w") as handle:
        json.dump({"runs": {"total": total, "core": core},
                   "first_reason": _suite["first"].most_common(),
                   "all_reasons": _suite["all"].most_common(),
                   "reason_sets": _suite["sets"].most_common(),
                   "by_file": {k: v.most_common() for k, v in sorted(_suite["by_file"].items())}},
                  handle, indent=1)


# ── inventory ───────────────────────────────────────────────────────────────────────────────


def family_of(path: Path) -> str:
    """Script family: the file stem without a trailing ' copy' (versions live in folders)."""
    return re.sub(r"\s*copy$", "", path.stem, flags=re.I)


def discover(root: Path) -> list[dict[str, Any]]:
    """Every .rts under root, one record per file, duplicates marked by content hash."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".rts")
    records, first_by_hash = [], {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({"path": str(path.relative_to(root)), "sha256": digest,
                         "family": family_of(path), "mtime": path.stat().st_mtime,
                         "duplicate_of": first_by_hash.get(digest)})
        first_by_hash.setdefault(digest, records[-1]["path"])
    newest: dict[str, dict[str, Any]] = {}
    for rec in records:
        best = newest.get(rec["family"])
        if best is None or rec["mtime"] > best["mtime"]:
            newest[rec["family"]] = rec
    for rec in records:
        rec["newest_in_family"] = newest[rec["family"]] is rec
    return records


# ── data requirements ───────────────────────────────────────────────────────────────────────


def _basename(raw: str) -> str:
    return str(raw).strip().strip('"').replace("\\", "/").rsplit("/", 1)[-1]


def data_requirements(script, text: str) -> dict[str, Any]:
    """Files and columns the script reads, as authored (not yet resolved)."""
    from photontest.rts_import import _ci_get

    model = script.source_model
    prices = [p for p in (_ci_get(s, "CSVFile") for s in model.import_sources) if p]
    if not prices and model.import_settings.csv_file:
        prices = [model.import_settings.csv_file]
    dvfs = [v for k, v in script.data_items if k.casefold() == "datavaluefile"]
    dvfs += [spec.path for spec in model.data_value_files]
    code = re.sub(r"//[^\n]*", "", text)
    sym_info = [v for v in (_ci_get(s, "SymInfoFile", "SymInfo") for s in model.import_sources) if v]
    return {"price_files": list(dict.fromkeys(str(p) for p in prices)),
            "sym_info_files": list(dict.fromkeys(str(p) for p in sym_info)),
            "data_file": model.execution_settings.data_file,
            "data_value_files": list(dict.fromkeys(str(p).strip().strip('"') for p in dvfs)),
            "uses_extra": bool(re.search(r"\bExtra\b", code))}


def resolve_data(req: dict[str, Any], data_map: dict[str, Path], default_price: str | None):
    """(price path, price provenance, DataValueFile bindings, missing list)."""
    missing, bindings = [], {}
    for raw in req["data_value_files"]:
        name = _basename(raw)
        if name in data_map:
            bindings[raw] = data_map[name]
        else:
            missing.append(f"DataValueFile {raw}")
    for raw in [*req["price_files"], *req.get("sym_info_files", [])]:  # declared Import inputs
        if _basename(raw) in data_map:
            bindings[raw] = data_map[_basename(raw)]
    price, provenance = None, None
    declared = [_basename(p) for p in req["price_files"]]
    available = [name for name in declared if name in data_map]
    if declared:
        if available:  # several Import blocks: the last available one, as RealTest's DataFile choice is not authored
            price, provenance = data_map[available[-1]], f"declared Import CSVFile {available[-1]}"
        else:
            missing.append("Import CSVFile " + ", ".join(req["price_files"]))
    elif default_price and default_price in data_map:
        price, provenance = data_map[default_price], f"script declares no price file; owner default {default_price}"
    else:
        missing.append("price data (script declares none and no default given)")
    return price, provenance, bindings, missing


# ── one script ──────────────────────────────────────────────────────────────────────────────


def _effective_options(options: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in options.items() if k not in _HEAVY_OPTIONS}
    for key in _HEAVY_OPTIONS:
        if options.get(key):
            out[key] = f"<{len(options[key])} entries>"
    return json.loads(json.dumps(out, default=str))


def census_one(path: Path, data_map: dict[str, Path], default_price: str | None,
               window: tuple[str, str, str], run: bool = True,
               sidecar: Path | None = None) -> dict[str, Any]:
    import pandas as pd

    from photontest.loader import load_raw
    from photontest.rts_import import _bind_rts_files, import_rts, parse_rts_file
    import photontest.realtest_execution as rx

    rec: dict[str, Any] = {}
    try:
        script = parse_rts_file(path)
        req = data_requirements(script, path.read_text(errors="replace"))
    except Exception as exc:  # noqa: BLE001
        script, req = None, None
        rec.update(status="import-refused", import_exception=f"{type(exc).__name__}: {exc}")
        return rec
    price, provenance, bindings, missing = resolve_data(req, data_map, default_price)
    rec.update(data_requirements=req, bindings={k: str(v) for k, v in bindings.items()})

    # Normal import, with the local file bindings a user would pass.
    try:
        loaded = load_raw(path, file_bindings=bindings or None)
        notes, rec["import_exception"] = loaded.notes, None
    except Exception as exc:  # noqa: BLE001
        notes, rec["import_exception"] = [], f"{type(exc).__name__}: {exc}"
    rec["import_notes"] = [{"level": n.level, "path": n.path, "message": n.message}
                           for n in notes if n.level in ("error", "warning")]
    if rec["import_exception"] or any(n.level == "error" for n in notes):
        rec["status"] = "import-refused"
        return rec

    if price is not None and req["uses_extra"]:
        header = pd.read_csv(price, nrows=0).columns
        if "Extra" not in header and "extra" not in header:
            missing.append(f"Extra column (not in {Path(price).name})")
    if missing:
        rec.update(status="missing-data", missing=missing)
        return rec
    if not run:
        rec["status"] = "runnable"
        return rec

    data_start, analysis_start, analysis_end = window
    rec.update(price_file=str(price), price_provenance=provenance, window=list(window))
    started = time.time()
    census = CoreCensus(sidecar)
    try:
        cfg, _ = import_rts(path, file_bindings=bindings or None)
        bound = _bind_rts_files(script, bindings) if bindings else script
        data = rx.load_ohlcv_csv(price, **rx._csv_loader_options(path, {}, cfg))
        dates = pd.DatetimeIndex(data.index.get_level_values("date")).tz_localize(None)
        data = data.loc[(dates >= pd.Timestamp(data_start)) & (dates <= pd.Timestamp(analysis_end))].copy()
        data, _ = rx._bind_data_value_files(data, path, bound.data, data_items=bound.data_items)
        cfg, _ = rx._apply_execution_config_overrides(cfg, manifest={}, data_columns=list(data.columns))
        manifest = {"engine_options": {"analysis_start": analysis_start, "analysis_end": analysis_end},
                    "initial_capital": 100000.0}
        rec["effective_options"] = _effective_options(rx._merged_engine_options(cfg, manifest))
        rec["panel"] = {"symbols": int(data.index.get_level_values("symbol").nunique()),
                        "bars": int(data.index.get_level_values("date").nunique())}
        with census:
            results = rx._run_photon(cfg, manifest, data)
        strategies = [r for r in results if str(r.get("strategy_name") or r.get("name")) != "PORTFOLIO"]
        rec["trades"] = int(sum(len(r.get("trades") or []) for r in strategies))
        rec["core_path"] = census.path()
        rec["core_calls"] = census.calls
        rec["status"] = "successful-core" if rec["core_path"] == "core" else "successful-loop"
    except Exception as exc:  # noqa: BLE001
        rec.update(status="execution-error", error=f"{type(exc).__name__}: {exc}"[:800],
                   traceback_tail=traceback.format_exc().splitlines()[-6:],
                   core_calls=census.calls)
    rec["run_seconds"] = round(time.time() - started, 1)
    return rec


# ── summary ─────────────────────────────────────────────────────────────────────────────────


def _refusal_label(note: dict[str, Any]) -> str:
    message = re.sub(r"'[^']*'", "<expr>", note["message"])
    message = re.sub(r"StatsGroup \S+ ", "StatsGroup <g> ", message)
    message = re.sub(r"key <expr>", "key <k>", message)
    message = re.sub(r"\b(\w+(?:\.\w+)?) -> \w+", "<dep>", message)
    message = re.sub(r"strategy members: .*", "strategy members: <names>", message)
    field = note["path"].rsplit(".", 1)[-1] if "." in note["path"] else note["path"]
    if "StatsGroup" in message:
        field = "StatsGroup"
    return f"[{field}] {message[:150]}"


def _rank(records: list[dict[str, Any]], labels_of) -> list[tuple[str, int, int, list[str]]]:
    """(label, distinct scripts by content, newest versions, newest families), most first."""
    scripts = collections.defaultdict(list)
    for rec in records:
        for label in set(labels_of(rec)):
            scripts[label].append(rec)
    rows = []
    for label, recs in scripts.items():
        fams = sorted({r["family"] for r in recs if r["newest_in_family"]})
        rows.append((label, len({r["sha256"] for r in recs}),
                     sum(r["newest_in_family"] for r in recs), fams))
    return sorted(rows, key=lambda row: (-row[1], -row[2], row[0]))


def summarize(records: list[dict[str, Any]], inventory_count: int) -> str:
    counts = collections.Counter(r["status"] for r in records)
    lines = ["# Real-script census summary", "",
             f"Inventory: {inventory_count} files, {len({r['sha256'] for r in records})} distinct by content.", "",
             "| Status | Files | Newest in family |", "|---|---:|---:|"]
    for status in STATUSES:
        lines.append(f"| {status} | {counts[status]} | "
                     f"{sum(r['status'] == status and r['newest_in_family'] for r in records)} |")
    lines.append(f"| **total** | **{sum(counts.values())}** | "
                 f"**{sum(r['newest_in_family'] for r in records)}** |")
    assert sum(counts.values()) == inventory_count, "census totals do not reconcile to the inventory"

    def refusal_labels(rec):
        if rec["status"] != "import-refused":
            return []
        if rec.get("import_exception"):
            return ["[exception] " + re.sub(r"'[^']*'", "<x>", rec["import_exception"])[:150]]
        return [_refusal_label(n) for n in rec["import_notes"] if n["level"] == "error"]

    def fallback_first(rec):
        return [normalize_reason(rec["core_path"])] if rec["status"] == "successful-loop" else []

    def fallback_all(rec):
        if rec["status"] != "successful-loop":
            return []
        return [normalize_reason(r) for c in rec.get("core_calls") or [] for r in c.get("census") or []]

    for title, labels in (("Import refusal reasons", refusal_labels),
                          ("Core fallback: first (stopping) reason", fallback_first),
                          ("Core fallback: every reason the core census finds", fallback_all)):
        lines += ["", f"## {title}", "", "| Reason | Distinct scripts | Newest versions | Newest families |",
                  "|---|---:|---:|---|"]
        for label, n, newest, fams in _rank(records, labels):
            label = label.replace("|", "/")
            lines.append(f"| {label} | {n} | {newest} | {', '.join(fams)[:200]} |")
    lines += ["", "## Missing data", "", "| Script | Missing |", "|---|---|"]
    for rec in records:
        if rec["status"] == "missing-data":
            lines.append(f"| {rec['path']} | {'; '.join(rec['missing'])} |")
    lines += ["", "## Executed", "", "| Script | Status | Trades | Seconds | Core path |", "|---|---|---:|---:|---|"]
    for rec in records:
        if rec["status"] in ("execution-error", "successful-core", "successful-loop"):
            path = rec.get("core_path") or rec.get("error", "")
            lines.append(f"| {rec['path']} | {rec['status']} | {rec.get('trades', '')} | "
                         f"{rec.get('run_seconds', '')} | {str(path).replace('|', '/')[:160]} |")
    return "\n".join(lines) + "\n"


# ── CLI ─────────────────────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--data", action="append", default=[], metavar="NAME=PATH",
                        help="local file for an authored file name (basename match)")
    parser.add_argument("--default-price", help="data name used when a script declares no price file")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-start", default="2025-01-01")
    parser.add_argument("--analysis-start", default="2026-01-01")
    parser.add_argument("--analysis-end", default="2026-07-08")
    parser.add_argument("--timeout", type=int, default=2400, help="seconds per script run")
    parser.add_argument("--one", help=argparse.SUPPRESS)
    parser.add_argument("--check-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    data_map = {name: Path(path) for name, path in (item.split("=", 1) for item in args.data)}
    window = (args.data_start, args.analysis_start, args.analysis_end)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.one:  # child process: one script, one JSON line on stdout
        rec = census_one(args.repository / args.one, data_map, args.default_price, window,
                         run=not args.check_only, sidecar=args.out / "core_path.json")
        sys.stdout.write("\n@@CENSUS@@" + json.dumps(rec, default=str) + "\n")
        return 0

    inventory = discover(args.repository)
    (args.out / "inventory.json").write_text(json.dumps(inventory, indent=1))
    results_path = args.out / "census.jsonl"
    done = {}
    if results_path.exists():  # resume
        for line in results_path.read_text().splitlines():
            rec = json.loads(line)
            done[rec["path"]] = rec

    def child(path: str, check_only: bool) -> dict[str, Any]:
        sidecar = args.out / "core_path.json"
        sidecar.unlink(missing_ok=True)
        command = [sys.executable, os.path.abspath(__file__), "--one", path,
                   "--repository", str(args.repository), "--out", str(args.out),
                   "--data-start", args.data_start, "--analysis-start", args.analysis_start,
                   "--analysis-end", args.analysis_end,
                   *(f"--data={d}" for d in args.data),
                   *([f"--default-price={args.default_price}"] if args.default_price else []),
                   *(["--check-only"] if check_only else [])]
        started = time.time()
        try:
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=args.timeout)
            payload = proc.stdout.rsplit("@@CENSUS@@", 1)
            if len(payload) == 2:
                return json.loads(payload[1])
            rec = {"status": "execution-error",
                   "error": f"child exit {proc.returncode}: {proc.stderr[-600:]}"}
        except subprocess.TimeoutExpired:
            rec = {"status": "execution-error", "error": f"timeout after {args.timeout}s",
                   "run_seconds": round(time.time() - started, 1)}
        if sidecar.exists():  # the path was decided before the run stopped
            rec["core_calls"] = json.loads(sidecar.read_text())
            rec["core_path"] = next((c["path"] for c in rec["core_calls"] if c["path"] != "core"), "core")
        return rec

    # Phase 1: import and data check of every file. Phase 2: run what is runnable.
    checked = {}
    for item in inventory:
        if item["path"] in done:
            continue
        source = item["duplicate_of"] if item["duplicate_of"] in checked else None
        checked[item["path"]] = dict(checked[source]) if source else child(item["path"], True)
        print(f"checked {checked[item['path']]['status']:16s} {item['path']}", flush=True)
    with results_path.open("a") as sink:
        for item in inventory:
            if item["path"] in done:
                continue
            rec = checked[item["path"]]
            if rec["status"] == "runnable":
                source = item["duplicate_of"]
                rec = ({k: v for k, v in done[source].items() if k not in item}
                       if source in done else child(item["path"], False))
            rec = {**item, **{k: v for k, v in rec.items() if k not in item}}
            done[item["path"]] = rec
            sink.write(json.dumps(rec, default=str) + "\n")
            sink.flush()
            print(f"{rec['status']:16s} {item['path']}", flush=True)
    records = [done[item["path"]] for item in inventory]
    (args.out / "SUMMARY.md").write_text(summarize(records, len(inventory)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
