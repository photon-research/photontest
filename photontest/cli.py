"""Root PhotonTest command-line dispatcher."""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
import warnings
from pathlib import Path
from typing import Any, Sequence


def main(argv: Sequence[str] | None = None) -> int:
    from photontest.utils.stdio import utf8_pipes

    utf8_pipes()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {"--version", "version"}:
        from photontest import __version__

        print(f"photontest {__version__}")
        return 0
    if args and args[0] == "-check":
        return _rts_check_main(args[1:])
    if args and args[0] in {"live", "trade", "paper", "test"}:  # what people type first: the command it is
        words = {"live": ["photontest-live"], "test": ["photontest", "-test"]}.get(args[0], ["photontest-live", "trade"])
        print(("To test a script: " if args[0] == "test" else "Live trading is PhotonLive's: ") + shlex.join([*words, *args[1:]]), file=sys.stderr)
        return 2
    if args and args[0] == "evening":
        from photontest.orders.evening import main as evening_main

        return evening_main(args[1:])
    if args and args[0] == "follow":
        from photontest.research.follow import main as follow_main

        return follow_main(args[1:])
    if args and args[0] in {"-test", "-scan", "-optimize", "-orders"}:
        return _rts_workflow_main(args[0][1:], args[1:])
    if args and args[0] == "expand":
        return _rts_expand_main(args[1:])
    if args and args[0] == "learn":
        return _learn_main(args[1:])
    if args and args[0] == "rt-audit":
        from photontest import rt_audit

        return rt_audit.main(args[1:])
    if args and args[0] == "rt-run":
        return _rt_run_main(args[1:])
    if args and args[0] == "rt-reconcile":
        return _rt_reconcile_main(args[1:])
    if args and args[0] == "import-trades":
        return _import_trades_main(args[1:])
    if args and args[0] == "support":
        from photontest.support_bundle import main as support_main

        return support_main(args[1:])
    if args and args[0] == "warmup":
        print("Nothing to prepare: PhotonTest runs at once after an install.")
        return 0
    if args and args[0] == "doctor":
        from photontest.doctor import main as doctor_main

        return doctor_main(args[1:])
    if args and args[0] in {"quickstart", "demo"}:  # "demo" is the older name, kept so earlier notes still work
        from photontest.quickstart import main as quickstart_main

        return quickstart_main(args[1:])
    if args and args[0] == "shortcut":
        from photontest.shortcut import main as shortcut_main

        return shortcut_main(args[1:])
    if args and args[0] == "reference":
        from photontest.reference import main as reference_main

        return reference_main(args[1:])
    if args and args[0] == "mcp":  # one name for MCP clients that start a PyPI package's own command (uvx photontest)
        from photontest_mcp.server import main as mcp_main

        mcp_main(args[1:])
        return 0
    if args and args[0] == "robust":
        from photontest.research.robust import main as robust_main

        return robust_main(args[1:])
    if args and args[0] == "signal":
        from photontest.research.signal_report import main as signal_main

        return signal_main(args[1:])
    if args and args[0] == "data":
        from photontest.app_services.services.data_quality import main as data_main

        return data_main(args[1:])
    if args and args[0] == "share":
        from photontest.share_cli import main as share_main

        return share_main(args[1:])

    parser = argparse.ArgumentParser(
        prog="photontest",
        description="New here? Run photontest doctor, then photontest quickstart.",
        epilog=(
            "RealTest workflows: photontest -test SCRIPT, -scan SCRIPT, "
            "-optimize SCRIPT, or -orders SCRIPT; photontest -check SCRIPT checks a script "
            "without running it. photontest evening SCRIPT makes tomorrow's order sheet from what you really hold. "
            "photontest follow SCRIPT freezes a script and shows how it does on every new day."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser(
        "quickstart",
        help="first run: download free daily ETF prices (no key), run the Classic ETF Portfolio book, write a report",
    )
    subparsers.add_parser(
        "share",
        help="share a backtest by link: shows what goes out, asks, uploads; also update, delete, list, rerun",
    )
    subparsers.add_parser(
        "expand",
        help="print a RealTest script with its PhotonTest shorthand written out as plain RealTest (Test mode)",
    )
    subparsers.add_parser(
        "learn",
        help="learn export SCRIPT --out FILE: write the dated forecasts of the script's Learn items; learn audit "
             "SCRIPT: placebo and cut tests of each Learn; learn compare SCRIPT: each strategy run alone, one row "
             "each; learn clean: delete the stored Learn fits; learn fit --deployment ID: fit and publish a live "
             "deployment's Learn items",
    )
    subparsers.add_parser(
        "rt-audit",
        help="audit a RealTest .rts script before running or migrating it",
    )
    subparsers.add_parser(
        "rt-run",
        help="run an imported RealTest .rts fixture through PhotonTest and emit artifacts",
    )
    subparsers.add_parser(
        "rt-reconcile",
        help="reconcile RealTest exports against PhotonTest rt-run artifacts",
    )
    subparsers.add_parser(
        "import-trades",
        help="import a RealTest/PhotonTest trade-list CSV and report its metrics; --against SCRIPT says since when a list "
             "of trades or orders differs from the script's own run, and why",
    )
    subparsers.add_parser(
        "support",
        help="create a local, redacted support bundle without uploading it",
    )
    subparsers.add_parser(
        "warmup",
        help="nothing to do since 0.12.0; kept for older install scripts",
    )
    subparsers.add_parser(
        "doctor",
        help="check this install first: Python, the Rust core (with a tiny run), cores, memory, data folders",
    )
    subparsers.add_parser(
        "shortcut",
        help="add a PhotonDesk icon (Start menu and Desktop on Windows, Applications on macOS, the app menu on "
             "Linux); --remove takes it away",
    )
    subparsers.add_parser(
        "robust",
        help="ask questions about one result: nearby settings, higher costs, the best trades, a later day, the order of the "
             "days, the market, how much money fits",
    )
    subparsers.add_parser(
        "signal",
        help="show what happened after a script's formula was high or low, or after its condition was true",
    )
    subparsers.add_parser(
        "data",
        help="data check FILE|SCRIPT|yahoo:SPY,QQQ: say in plain words what looks wrong in the prices",
    )
    subparsers.add_parser(
        "reference",
        help="reference check [PACK]: check this install and data reproduce a reference run within practical limits; "
             "reference make SCRIPT --out PACK: write one",
    )
    subparsers.add_parser(
        "mcp",
        help="run the MCP server for AI agents, the same as photontest-mcp (needs the mcp extra)",
    )
    parser.parse_args(args)
    parser.print_help()
    return 0


_DATA_HELP = ("dataset for a script without Import: a CSV/Parquet path, yahoo:SPY,QQQ (free daily prices, downloaded "
              "once and saved) or a JSON mapping "
              "(overrides PHOTONTEST_DEFAULT_DATA and the default_data setting)")


def _parse_bindings(values: Sequence[str]) -> dict[str, str]:
    file_bindings = {}
    for binding in values:
        source, separator, local = binding.partition("=")
        if not separator or not source or not local:
            raise ValueError(f"invalid --bind value {binding!r}; expected SOURCE=LOCAL")
        file_bindings[source] = local
    return file_bindings


def _rts_check_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest -check",
        description="Check a RealTest script with the run's compiler, without running it. An Import file is read once.",
    )
    parser.add_argument("script", help="Path to a RealTest .rts script")
    parser.add_argument("--json", action="store_true", help="emit the diagnostics as JSON")
    parser.add_argument("--mode", default="test", choices=["test", "scan", "optimize", "orders"],
                        help="the workflow the script is checked for (default: test)")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="bind an RTS source path to a local file; may be repeated")
    parser.add_argument("--data", help=_DATA_HELP)
    parser.add_argument("--realtest", action="store_true",
                        help="also report each PhotonTest addition the script uses as an error (known additions "
                             "only; it does not certify that native RealTest runs the script)")
    parser.add_argument("--live", action="store_true",
                        help="say whether live can read the script: what live refuses, and what to write instead")
    parsed = parser.parse_args(list(argv))
    if parsed.live:
        if parsed.mode != "test" or parsed.bind or parsed.data or parsed.realtest:
            parser.error("--live reads the script as it is: leave out --mode, --bind, --data and --realtest")
        return _live_check(parsed.script, parsed.json)
    try:
        file_bindings = _parse_bindings(parsed.bind)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from photontest.rts_additions import additions_json, ensemble_lines, ensembles_json, summary_line
    from photontest.rts_check import check_rts_with_additions

    diagnostics, additions, ensembles = check_rts_with_additions(
        parsed.script, mode=parsed.mode, file_bindings=file_bindings or None, data=parsed.data,
        realtest=parsed.realtest, read_file=True)
    errors = sum(item.severity == "error" for item in diagnostics)
    warnings = sum(item.severity == "warning" for item in diagnostics)
    if parsed.json:
        payload = {
            "status": "refused" if errors else "ok",
            "diagnostics": [item.to_dict() for item in diagnostics],
        }
        if additions:  # only then, so a script without additions keeps its exact JSON
            payload["photontest_additions"] = additions_json(additions)
        if ensembles:
            payload["ensembles"] = ensembles_json(ensembles)
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        for item in diagnostics:
            if item.code == "data.read":
                print(item.message)
        for item in diagnostics:
            if item.severity in {"error", "warning"}:
                print(item.format())
        if additions:
            print(summary_line(additions))
        for line in ensemble_lines(ensembles):
            print(line)
        print(f"check: {errors} error{'s' * (errors != 1)}, {warnings} warning{'s' * (warnings != 1)}"
              if errors or warnings else "check: ok. Prices and history are checked by the test.")
    return 2 if errors else 0


def _live_check(script: str, as_json: bool) -> int:
    from photontest.live_check import CAN_READ, can_go_live, problem_lines, script_lines
    from photontest.rts_variants import outgoing

    try:
        sent, _, here = outgoing(script)
    except (OSError, ValueError) as exc:
        return _print_refusal(exc, as_json)
    answer = here(can_go_live(**sent))
    if as_json:
        print(json.dumps({"status": "refused" if answer["problems"] else "ok", **answer}, indent=2, sort_keys=True))
    else:
        print(*([problem_lines(answer)] if answer["problems"] else [*script_lines(answer["script"]), CAN_READ]),
              "To trade it you need PhotonLive Pro, sold separately, and an Alpaca paper account: "
              "https://github.com/photon-research/photontest#free-and-paid", sep="\n")
    return 2 if answer["problems"] else 0


def _rts_expand_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest expand",
        description="Print a RealTest script with its PhotonTest shorthand (Ensemble, Hold, Symbols, Filter, "
                    "Default, Budget, Using: @Group) written out as plain RealTest, for Test mode. The script "
                    "imports and trades the same.",
    )
    parser.add_argument("script", help="Path to a RealTest .rts script")
    parser.add_argument("--output", metavar="FILE",
                        help="write the script to FILE instead of printing it; paths relative to the script become "
                             "absolute when FILE is in another folder")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="bind an RTS source path to a local file; may be repeated. A bound path stays as "
                             "written: run the expanded script with the same --bind")
    parser.add_argument("--data", help=_DATA_HELP)
    parsed = parser.parse_args(list(argv))
    try:
        file_bindings = _parse_bindings(parsed.bind)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from photontest.rts_check import RtsRefusal
    from photontest.rts_expand import expand_rts

    try:
        text = expand_rts(parsed.script, file_bindings=file_bindings or None, output_path=parsed.output,
                          data=parsed.data)
    except RtsRefusal as refusal:
        for item in refusal.diagnostics:
            print(item.format(), file=sys.stderr)
        return 2
    if parsed.output:
        with open(parsed.output, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
    else:
        sys.stdout.write(text)
    return 0


def _print_core(result: Any) -> None:
    """The `core:` line: the core that ran, and why Rust fell back if it did."""
    if getattr(result, "core_path", None):
        fallback = (getattr(result, "core_fallback", None) or {}).get("reason")
        print(f"core: {result.core_path}" + (f" (fallback: {fallback})" if fallback else ""))


def _learn_run_args(command: argparse.ArgumentParser) -> None:
    """The arguments ``learn export``, ``learn audit`` and ``learn compare`` share with ``-test``."""
    command.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                         help="bind an RTS source path to a local file; may be repeated")
    command.add_argument("--data", help=_DATA_HELP)
    command.add_argument("--holdout-start", metavar="DATE",
                         help="end the sample the bar before DATE, as photontest -test --holdout-start does")
    command.add_argument("--core", choices=["python", "rust", "rust_only"], default=None,
                         help="backtest core, as for photontest -test (default: rust)")


def _learn_run(parsed: argparse.Namespace, options: dict[str, Any]) -> Any:
    """Run the script as ``photontest -test`` does, with extra engine ``options``."""
    from photontest.engine.rust.dispatch import CoreFallbackWarning
    from photontest.realtest_execution import run_rts

    file_bindings = _parse_bindings(parsed.bind)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreFallbackWarning)
        return run_rts(parsed.script, mode="test", file_bindings=file_bindings or None, data=parsed.data,
                       engine_options={**options, **({"core": parsed.core} if parsed.core else {})},
                       holdout_start=parsed.holdout_start, trial_log=False)


# PhotonLive Pro, the separate live trading package (not in the free PhotonTest).
_LIVE_PACKAGE = "photontest_live"


def _learn_main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(prog="photontest learn", description="Work with a script's Learn(...) items.")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser(
        "export",
        help="write the dated forecasts of the script's Learn items",
        description="Run the script as photontest -test does (the same test window, test end and holdout, and the "
                    "files the script saves) and write its Learn forecasts to FILE: Date[,Time],Symbol and one "
                    "column per Learn item, the layout a DataValueFile item reads.",
    )
    export.add_argument("script", help="Path to a RealTest .rts script with Learn items")
    export.add_argument("--out", required=True, metavar="FILE", help="the CSV file to write")
    _learn_run_args(export)
    audit = commands.add_parser(
        "audit",
        help="placebo and cut tests of the script's Learn items",
        description="Run the script once as photontest -test does and test each Learn item: a placebo (the same "
                    "Learn trained and scored on outcomes one year of bars later, which should show no skill) and "
                    "the cut test (the item fitted again on data cut at three dates; every forecast up to each cut "
                    "must stay the same). Exit code 1 when a cut test fails.",
    )
    audit.add_argument("script", help="Path to a RealTest .rts script with Learn items")
    _learn_run_args(audit)
    compare = commands.add_parser(
        "compare",
        help="run each strategy alone and print one row each",
        description="Run each Strategy of the script alone (or the ones --strategies names, in that order) on the "
                    "same data, bindings and holdout, and print NetProfit, CAGR, MaxDD, Sharpe, MAR, Trades and the "
                    "core of each: the unfiltered setup beside its Learn-filtered and Learn-sized versions. A "
                    "Template name runs as its own baseline (Strategy: <name>, Using: <name>). Each run fits its "
                    "own Learn items; later runs read them from the fit store. Runs alone differ from the "
                    "shared-capital portfolio run of photontest -test. Exit code 1 when a run fails or the runs "
                    "used different cores (a Rust fallback; run again with --core python).",
    )
    compare.add_argument("script", help="Path to a RealTest .rts script")
    compare.add_argument("--strategies", metavar="NAMES",
                         help="comma-separated Strategy or Template names (default: every Strategy)")
    compare.add_argument("--workers", type=int, default=1, metavar="N",
                         help="runs at a time, 1 to 4 (default: 1)")
    _learn_run_args(compare)
    commands.add_parser("clean", help="delete every stored Learn fit and print the space freed",
                        description="Delete every stored Learn fit (the fit store) and print how many and the "
                                    "space freed. Later runs train their models again.")
    fit = commands.add_parser(
        "fit", help="fit and publish a live or paper deployment's Learn items",
        description="Fit the approved version's Learn items on the deployment's committed bars (its cycle log, or "
                    "the bars its first activation saved) and publish the newest fit, the previous one and the "
                    "history forecasts for the deployment. The daemon runs this as a capped child after a batch; "
                    "run by hand it does the same. One fit runs per machine; others wait for it. Never touches a broker "
                    "or the cycle log. Exit 0 published, 2 refused, 75 its committed input is gone (retried by the "
                    "next batch).")
    fit.add_argument("--deployment", required=True, metavar="ID", help="the deployment id")
    fit.add_argument("--version", metavar="REF", help="the approved version ref (default: the cycle log's)")
    fit.add_argument("--through", metavar="BAR", help="use the committed bars up to this bar only")
    fit.add_argument("--data-dir", default=os.environ.get("PHOTONTEST_LIVE_DATA_DIR") or "~/.local/share/photontest_live",
                     metavar="DIR", help="the live daemon's data folder (default: $PHOTONTEST_LIVE_DATA_DIR or "
                                         "%(default)s)")
    fit.add_argument("--opening", metavar="ID", help=argparse.SUPPRESS)   # the daemon's committed session
    fit.add_argument("--bootstrap", action="store_true", help="fit the bars the last opening attempt saved")
    parsed = parser.parse_args(list(argv))
    if parsed.command == "fit":
        try:
            from photontest_live.learn_live import fit_deployment
        except ModuleNotFoundError as exc:
            if exc.name != _LIVE_PACKAGE:
                raise
            print("PhotonLive Pro is not installed: `learn fit` fits a live deployment's Learn items. "
                  "Backtest Learn runs need nothing extra.", file=sys.stderr)
            return 2
        try:
            return fit_deployment(parsed.data_dir, parsed.deployment, parsed.version, parsed.through,
                                  opening=parsed.opening, bootstrap=parsed.bootstrap)
        except Exception as exc:
            return _print_refusal(exc, False)
    if parsed.command == "compare":
        return _learn_compare(parsed)
    if parsed.command == "clean":
        from photontest.learn import store

        folder = store.store_dir()
        if folder is None:
            print("the Learn fit store is off (PHOTONTEST_LEARN_STORE=off); nothing to delete")
            return 0
        fits, freed = store.clean()
        print(f"deleted {fits} fits, {freed / 1e6:.1f} MB freed, from {folder}")
        return 0
    if parsed.command == "export":
        out = Path(parsed.out).expanduser().resolve()
        if out.suffix.lower() != ".csv":
            print(f"error: --out must be a .csv file, not {parsed.out}", file=sys.stderr)
            return 2
        options: dict[str, Any] = {"learn_export_path": str(out)}
    else:
        options = {"learn_audit": {}}
    try:
        result = _learn_run(parsed, options)
    except Exception as exc:
        return _print_refusal(exc, False)
    from photontest.cli_results import learn_result
    from photontest.learn.report import audit_failed, audit_lines, learn_lines

    block = learn_result(result.results)
    if block is None:
        done = "nothing was exported" if parsed.command == "export" else "nothing to audit"
        print(f"error: {parsed.script} has no Learn item; {done}", file=sys.stderr)
        return 2
    names = ", ".join(item["name"] for item in block["items"])
    if parsed.command == "audit":
        print(f"audit of {parsed.script}: Learn: {names}")
        _print_core(result)
        for line in audit_lines(block):
            print(line)
        return 1 if audit_failed(block) else 0
    import pandas as pd

    table = pd.read_csv(out, usecols=["Symbol"])
    print(f"wrote {out}: {len(table)} rows, {table['Symbol'].nunique()} symbols, Learn: {names}")
    _print_core(result)
    for line in learn_lines(block):
        print(line)
    return 0


def _learn_compare(parsed: argparse.Namespace) -> int:
    """``photontest learn compare``: each named Strategy or Template run alone (``rts_variants.prepare_alone``)."""
    from photontest.engine.rust.dispatch import CoreFallbackWarning
    from photontest.rts_variants import execute_plan, prepare_alone

    only = None
    if parsed.strategies is not None:
        only = [name.strip() for name in parsed.strategies.split(",") if name.strip()]
    try:
        plan = prepare_alone(parsed.script, workers=parsed.workers, data=parsed.data, include_portfolio=False,
                             only=only, file_bindings=_parse_bindings(parsed.bind) or None,
                             holdout_start=parsed.holdout_start,
                             engine_options={"core": parsed.core} if parsed.core else None)
    except Exception as exc:
        return _print_refusal(exc, False)
    # One solo run per strategy: a StatsGroup is a shared-capital view of several, so it gets no row.
    plan["jobs"] = [job for job in plan["jobs"] if job["unit"]["kind"] != "statsgroup"]
    if not plan["jobs"]:
        print(f"error: {parsed.script} has no Strategy to run; name a Template with --strategies", file=sys.stderr)
        return 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CoreFallbackWarning)
        rows = execute_plan({**plan, "kind": "rows"})
    cores = {row.get("core_path") for row in rows if row.get("status") == "completed"}
    if len(cores) > 1:
        ran = ", ".join(f"{row['unit']['name']}: {row.get('core_path')}" for row in rows
                        if row.get("status") == "completed")
        print(f"error: the rows ran on different backtest cores ({ran}), so they do not compare; run again with "
              "--core python to run every row on the Python core", file=sys.stderr)
        return 1
    print(f"learn compare of {parsed.script}: each strategy run alone on the same data, bindings and holdout (not "
          "the shared-capital portfolio run)")
    print(f"{'strategy':<18} {'NetProfit':>12} {'CAGR':>9} {'MaxDD':>9} {'Sharpe':>7} {'MAR':>7} {'Trades':>7}  core")
    failed = False
    for row in rows:
        unit = row["unit"]
        name = unit["name"] + (" (template)" if unit["kind"] == "template" else "")
        if row.get("status") != "completed":
            failed = True
            print(f"{name:<18} failed: {row.get('error')}")
            continue
        metrics = row.get("metrics") or {}

        def number(key: str, text: str) -> str:
            value = metrics.get(key)
            return "n/a" if value is None else text.format(value)

        fallback = (row.get("core_fallback") or {}).get("reason")
        print(f"{name:<18} {number('NetProfit', '{:.2f}'):>12} {number('CAGR', '{:.2%}'):>9} "
              f"{number('MaxDD', '{:.2f}%'):>9} {number('Sharpe', '{:.2f}'):>7} {number('MAR', '{:.2f}'):>7} "
              f"{number('Trades', '{:.0f}'):>7}  {row.get('core_path')}" + (f" (fallback: {fallback})" if fallback else ""))
    return 1 if failed else 0


def _rts_workflow_main(mode: str, argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"photontest -{mode}",
        description=f"Run a RealTest -{mode} workflow through PhotonTest.",
    )
    parser.add_argument("script", help="Path to a RealTest .rts script")
    parser.add_argument("--output", help=("Directory for results: -test writes report.html, summary.csv, trades.csv and "
                                          "equity.csv there, beside any files the script requests" if mode == "test"
                                          else "Directory for results: -optimize writes trials.csv, one row per test, "
                                          "beside any files the script requests" if mode == "optimize"
                                          else "Directory for requested output files"))
    parser.add_argument("--json", action="store_true", help="emit a machine-readable summary")
    parser.add_argument(
        "--bind",
        action="append",
        default=[],
        metavar="SOURCE=LOCAL",
        help="bind an RTS source path to a local file; may be repeated",
    )
    parser.add_argument("--data", help=_DATA_HELP)
    parser.add_argument("--core", choices=["python", "rust", "rust_only"], default=None,
                        help="RTS backtest core (default: rust for Test, Optimize and Orders; Scan uses python); "
                             "rust_only stops with an error instead of falling back to python")
    if mode == "test":
        parser.add_argument("--check-columns", action="store_true",
                            help="look-ahead check: run the script's columns and weights books again on cut and changed "
                                 "data; one that reads the future stops the run (PhotonTest)")
        parser.add_argument("--offset", metavar="mNN",
                            help="run one offset alone: the script on bars that close NN minutes before the round "
                                 "hour or day, with that offset's values from its Offsets section (PhotonTest)")
        parser.add_argument("--write-stream", metavar="DIR",
                            help="also write this book's stream there: meta.json, daily.csv, fills.csv and "
                                 "positions.csv, the plain files a combiner reads (PhotonTest; reads the bars "
                                 "again to mark the positions)")
    if mode in {"test", "optimize"}:
        parser.add_argument("--trial-log", metavar="PATH",
                            help="count this run (each Optimize trial) in this file instead of the one PhotonTest "
                                 "keeps on this computer")
        parser.add_argument("--no-trial-log", dest="trial_log", action="store_false",
                            help="do not count this run")
        parser.add_argument("--holdout-start", metavar="DATE",
                            help="set the days from DATE on aside: this and every later run of the script stops before "
                                 "them")
        parser.add_argument("--open-holdout", metavar="REASON",
                            help="show the days set aside alone, once, for this one setup; the opening is recorded")
        parser.add_argument("--reopen", action="store_true",
                            help="allow another --open-holdout of the same days (recorded too)")
        parser.add_argument("--new-project", action="store_true",
                            help="a completely new script under an old name: start its own count and its own days")
    parsed = parser.parse_args(list(argv))
    # One run: keeping its indicator columns for a later run only costs memory. A caller's later runs keep their cache.
    no_reuse = mode == "test" and "PHOTON_RUST_CACHE_GB" not in os.environ
    if no_reuse:
        os.environ["PHOTON_RUST_CACHE_GB"] = "0"

    try:
        file_bindings = _parse_bindings(parsed.bind)

        # Workflow and engine dependencies stay out of ordinary CLI startup.
        from photontest.engine.results import DataNotice
        from photontest.engine.rust.dispatch import CoreFallbackWarning
        from photontest.realtest_execution import run_rts

        # B19 options reach run_rts only when given.
        trial_options = {name: value for name in ("trial_log", "holdout_start", "open_holdout", "reopen", "new_project",
                                                 "offset")
                         if (value := getattr(parsed, name, None)) or value is False and name == "trial_log"}
        if mode == "optimize" and not parsed.json:
            trial_options["announce"] = lambda line: print(line, flush=True)
        with warnings.catch_warnings():
            # A Rust fallback is said once, the moment it happens (before the slower Python run), on stderr; the
            # summary below repeats it on the core line.
            warnings.simplefilter("always", CoreFallbackWarning)
            shown = warnings.showwarning

            def show(message, category, *args, **kwargs):
                if issubclass(category, CoreFallbackWarning):
                    print(f"note: {message} --core rust_only stops instead.", file=sys.stderr, flush=True)
                elif not issubclass(category, DataNotice):  # the run's notes, printed below, say those
                    shown(message, category, *args, **kwargs)

            warnings.showwarning = show
            result = run_rts(
                parsed.script,
                mode=mode,
                file_bindings=file_bindings or None,
                output_dir=parsed.output,
                data=parsed.data,
                engine_options={**({"core": parsed.core} if parsed.core else {}),
                                **({"check_columns": True} if getattr(parsed, "check_columns", False) else {})} or None,
                **trial_options,
            )
    except Exception as exc:
        return _print_refusal(exc, parsed.json)
    finally:
        if no_reuse:
            del os.environ["PHOTON_RUST_CACHE_GB"]

    artifacts = {name: str(path) for name, path in result.artifact_paths.items()}
    table_rows = {name: len(table) for name, table in result.tables.items()}
    notes = getattr(result, "notes", ())
    optimized = getattr(result, "optimize", None)
    report, result_files = None, {}
    if parsed.output and mode in {"test", "optimize"}:
        from photontest.cli_results import input_files

        used = str((result.data_used or {}).get("source") or "")
        kept = [*artifacts.values(), *input_files(parsed.script, used, file_bindings)]
    if optimized and parsed.output:
        from photontest.cli_results import write_trials

        try:
            result_files = write_trials(result.tables["trials"], parsed.output, kept)
        except OSError as exc:
            print(f"error: could not write results to {parsed.output}: {exc}", file=sys.stderr)
            return 2
    if result.mode == "test":
        from photontest.cli_results import build_report, write_offset_result_files, write_result_files

        report = build_report(result.results)
        if parsed.output:
            try:
                result_files = write_result_files(
                    report, result.results, parsed.output, kept,
                    page={"title": Path(parsed.script).stem, "script": str(parsed.script),
                          "core": result.core_path, "data": used, "held": result.spy})
                result_files.update(write_offset_result_files(result.results, parsed.output, kept))
            except OSError as exc:
                print(f"error: could not write results to {parsed.output}: {exc}", file=sys.stderr)
                return 2
        if getattr(parsed, "write_stream", None):
            # The result carries no data panel, so the bars are read again to mark the positions.
            from photontest.research.book_stream import load_script_panel, write_book_stream

            try:
                panel = load_script_panel(parsed.script, data=parsed.data,
                                          engine_options={"core": parsed.core} if parsed.core else None,
                                          file_bindings=file_bindings or None)
                write_book_stream(result.results, panel, parsed.write_stream,
                                  meta={"data_snapshot": str(result.data_used.get("source", ""))})
            except (OSError, ValueError) as exc:
                print(f"error: could not write the book stream to {parsed.write_stream}: {exc}", file=sys.stderr)
                return 2
            result_files["book_stream"] = str(parsed.write_stream)
    if parsed.json:
        summary = {
            "mode": result.mode,
            "status": "completed",
            "tables": table_rows,
            "artifacts": artifacts,
            "data": result.data_used,
            "core_path": getattr(result, "core_path", None),
            "core_fallback": getattr(result, "core_fallback", None),
        }
        if report is not None:
            summary.update(report, result_files=result_files)
            if "after_tax" in report:
                from photontest.cli_results import after_tax_numbers

                summary["after_tax"] = after_tax_numbers(report["after_tax"])
            offset_set = (result.results[0].get("offset_set") if result.results else None)
            if offset_set is not None:
                summary["offset_set"] = _json_safe(offset_set)
        if result.mode == "orders":
            for name in ("orders", "undecided_at_close"):
                table = result.tables.get(name)
                summary[name] = [] if table is None else table.to_dict("records")
            if "weights_at_last_close" in result.tables:
                summary["weights_at_last_close"] = result.tables["weights_at_last_close"].to_dict("records")
        if notes:
            summary["notes"] = list(notes)
        funding = _funding_total(result.results)
        if funding is not None:
            summary["funding"] = funding
        nonfinite = _nonfinite_quantity(result.results)
        if nonfinite:
            summary["nonfinite_quantity"] = nonfinite
        if getattr(result, "trial_log", None) is not None:
            summary["trial_log"] = result.trial_log
        if result.mode == 'optimize':
            from photontest.cli_results import shown_score
            summary['trials'] = result.optimization.n_trials
            summary['seed'] = result.optimization.seed
            summary['best'] = dict(result.optimization.best.config)
            summary['score'] = shown_score(result.optimization.best.objective)
            summary.update(optimize=optimized, result_files=result_files)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        return 0

    from photontest.research.cli_options import with_options
    print(f"-{result.mode} status: completed")
    for note in notes:
        print(f"info: {with_options(note)}")
    _print_core(result)
    if result.data_used:
        used = result.data_used
        source = used['source'] if len(used['source']) <= 200 else used['source'][:200] + "..."
        print(f"data: {source} [{used['origin']}] {used['rows']} rows, {used['symbols']} symbols, "
              f"{used['first_bar']} .. {used['last_bar']}" + (f", {used['prices']}" if used.get('prices') else ""))
        missing = used.get("prices_missing") or {}
        if missing.get("total"):
            worst = sorted(missing["by_symbol"].items(), key=lambda item: (-item[1], item[0]))[:5]
            print(f"prices: {missing['total']} bars without a {used['datasets']['prices']} record became missing "
                  f"bars ({', '.join(f'{symbol} {count}' for symbol, count in worst)}"
                  f"{', ...' if len(missing['by_symbol']) > 5 else ''})")
    funding = _funding_total(result.results)
    if funding is not None:
        print(f"funding: {funding:,.2f} (negative: paid)")
    for name, report in _nonfinite_quantity(result.results).items():
        print(f"{name}: {report['count']} entries skipped: Quantity was NaN or infinite "
              f"(first {report['first_date']}, symbols {', '.join(report['symbols'])})")
    trial = getattr(result, "trial_log", None)
    if trial and trial["registry_key"]:
        from photontest.research.tries import tries_line

        print(tries_line(trial))
    if report is not None:
        from photontest.cli_results import report_lines

        for line in report_lines(report, result.spy):
            print(line)
    if optimized:
        from photontest.cli_results import optimize_lines

        print("")
        for line in optimize_lines(optimized):
            print(line)
    for name, path in artifacts.items():
        print(f"{name}: {path}")
    if result_files:
        print("")
        for name, path in result_files.items():
            print(f"{name}: {path}")
    has_saved_scan = any(name.casefold() == "savescanas" for name in artifacts)
    if result.mode == "scan" and not has_saved_scan:
        for table in result.tables.values():
            print(table.to_string(index=False))
    return 0


def _nonfinite_quantity(results) -> dict:
    """A3c: each strategy's entries refused because Quantity was NaN or infinite, by strategy name."""
    return {str(row.get("strategy_name")): row["nonfinite_quantity"] for row in results or []
            if row.get("nonfinite_quantity")}


def _json_safe(value):
    """``value`` with every NaN or infinite float replaced by None (strict JSON has no NaN)."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _funding_total(results) -> float | None:
    """Total Settings Funding cash flow of a run's trades, or None when the run charged none.

    The PORTFOLIO result already holds every account trade; without it, the account
    strategies count once each and trackers (analytic copies) not at all.
    """
    results = list(results or [])
    portfolio = [result for result in results if result.get("strategy_name") == "PORTFOLIO"]
    counted = portfolio or [result for result in results if not result.get("is_tracker")]
    amounts = [trade["funding_accrual"] for result in counted for trade in result.get("trades") or []
               if "funding_accrual" in trade]
    return float(sum(amounts)) if amounts else None


def _print_refusal(exc: Exception, as_json: bool) -> int:
    """Print a refused run: FILE:LINE:COL per located reason, or the JSON list (exit 2)."""
    from photontest.research.cli_options import with_options
    from photontest.rts_check import RtsRefusal

    diagnostics = list(exc.diagnostics) if isinstance(exc, RtsRefusal) else []
    if as_json:
        print(json.dumps({
            "status": "refused",
            "message": str(exc),
            "diagnostics": [item.to_dict() for item in diagnostics],
        }, indent=2, sort_keys=True))
    elif diagnostics:
        for item in diagnostics:
            print(item.format(), file=sys.stderr)
    else:
        print(f"error: {with_options(str(exc))}", file=sys.stderr)
    return 2


def _rt_run_main(argv: Sequence[str]) -> int:
    from photontest.realtest_execution import (
        RealTestExecutionRequest,
        run_realtest_imported_case,
    )

    parser = argparse.ArgumentParser(
        prog="photontest rt-run",
        description=(
            "Run an imported RTS fixture through PhotonTest and emit source-run artifacts. "
            "This does not execute RealTest."
        ),
    )
    parser.add_argument("script", help="Path to a RealTest .rts script")
    parser.add_argument("--fixture-manifest", required=True, help="Fixture manifest JSON")
    parser.add_argument("--output", required=True, help="Output artifact directory")
    parser.add_argument("--json", action="store_true", help="emit machine-readable summary")
    parsed = parser.parse_args(list(argv))

    try:
        result = run_realtest_imported_case(
            RealTestExecutionRequest(
                source_path=parsed.script,
                fixture_manifest_path=parsed.fixture_manifest,
                output_dir=parsed.output,
            )
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    payload = {
        "status": result.status,
        "output_dir": str(result.output_dir),
        "artifacts": {name: str(path) for name, path in result.artifact_paths.items()},
        "blocked_reasons": list(result.blocked_reasons),
    }
    if parsed.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"rt-run status: {result.status}")
        print(f"output: {result.output_dir}")
        if result.blocked_reasons:
            print("blocked reasons:")
            for reason in result.blocked_reasons:
                print(f"  - {reason}")
    return 0 if result.status == "completed" else 2


def _rt_reconcile_main(argv: Sequence[str]) -> int:
    from photontest.realtest_reconciliation import (
        RealTestReconciliationRequest,
        reconcile_realtest_exports,
    )

    parser = argparse.ArgumentParser(
        prog="photontest rt-reconcile",
        description="Compare RealTest exports with PhotonTest rt-run artifacts and write reconciliation JSON.",
    )
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--photontest-dir", required=True)
    parser.add_argument("--realtest-dir")
    parser.add_argument("--source")
    parser.add_argument("--realtest-trades")
    parser.add_argument("--realtest-stats")
    parser.add_argument("--realtest-testlist")
    parser.add_argument("--realtest-history")
    parser.add_argument("--photontest-trades")
    parser.add_argument("--photontest-stats")
    parser.add_argument("--photontest-testlist")
    parser.add_argument("--output", required=True)
    parser.add_argument("--json", action="store_true", help="emit machine-readable summary")
    parsed = parser.parse_args(list(argv))

    result = reconcile_realtest_exports(
        RealTestReconciliationRequest(
            case_id=parsed.case_id,
            output_path=parsed.output,
            photontest_dir=parsed.photontest_dir,
            realtest_dir=parsed.realtest_dir,
            source_path=parsed.source,
            realtest_trades=parsed.realtest_trades,
            realtest_stats=parsed.realtest_stats,
            realtest_testlist=parsed.realtest_testlist,
            realtest_history=parsed.realtest_history,
            photontest_trades=parsed.photontest_trades,
            photontest_stats=parsed.photontest_stats,
            photontest_testlist=parsed.photontest_testlist,
        )
    )
    payload = {
        "status": result.status,
        "output": str(result.output_path),
        "mismatch_count": result.mismatch_count,
        "mismatch_buckets": result.mismatch_buckets,
    }
    report = json.loads(Path(result.output_path).read_text(encoding="utf-8"))
    if "rt_compare_native_lookahead" in report:
        payload["rt_compare_native_lookahead"] = report["rt_compare_native_lookahead"]
    if parsed.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(f"rt-reconcile status: {result.status}")
        if "rt_compare_native_lookahead" in payload:
            print(
                "comparison rt_compare_native_lookahead: "
                f"{str(payload['rt_compare_native_lookahead']).lower()}"
            )
        print(f"output: {result.output_path}")
        if result.mismatch_count:
            print(f"mismatches: {result.mismatch_count}")
    # Distinct exit codes so a script can tell "the numbers disagree" from "the evidence
    # proves nothing" from "a side never ran" without parsing JSON. Anything non-zero remains
    # non-promotable.
    return {"matched": 0, "mismatched": 2, "not_comparable": 3}.get(result.status, 4)


def _compare_trades_main(ns: argparse.Namespace) -> int:
    from photontest.realtest_execution import run_rts
    from photontest.research.book_stream import script_prices
    from photontest.research.compare_trades import compare_trades

    try:
        inputs = {"data": ns.data, "file_bindings": _parse_bindings(ns.bind) or None}
        _, prices = script_prices(ns.against, **inputs)
        answer = compare_trades(run_rts(ns.against, trial_log=False, _loaded_data=prices, **inputs), ns.path, data=prices)
    except Exception as exc:
        return _print_refusal(exc, ns.json)
    print(json.dumps(answer.to_dict(), indent=2) if ns.json else answer)
    return 0


def _import_trades_main(argv: Sequence[str]) -> int:
    """Import an external trade list and report its metrics.

    Replaces the `/import` page of the deprecated NiceGUI app. The analysis engine
    (`app_services.services.trade_import`) was never GUI-coupled, so this is a thin driver
    over `load_trade_csv` — and unlike the page it replaces, it is scriptable. PhotonDesk
    has no trade-list import, so without this the capability would lose its only surface.
    """
    parser = argparse.ArgumentParser(
        prog="photontest import-trades",
        description="Import a RealTest or PhotonTest trade-list CSV and report its metrics.",
    )
    parser.add_argument("path", help="path to the trade-list CSV")
    parser.add_argument(
        "--format", dest="format_type", default="auto",
        choices=["auto", "realtest", "photontest", "custom"],
        help="input format; 'auto' detects from the header",
    )
    parser.add_argument(
        "--initial-capital", type=float, default=100_000.0,
        help="starting capital used to build the equity curve",
    )
    parser.add_argument("--name", help="display name (defaults to the filename)")
    parser.add_argument(
        "--json", action="store_true",
        help="emit the full imported record as JSON instead of a summary",
    )
    parser.add_argument(
        "--no-save", action="store_true",
        help="analyse without persisting the import to the local import store",
    )
    parser.add_argument("--against", metavar="SCRIPT", help="run this .rts script and say since when the file's trades differ from it, and why. "
                        "Reads a RealTest or PhotonTest trade list, Alpaca's account activities, or any table with a day, a symbol, buy or "
                        "sell, shares and a price. Nothing is saved")
    parser.add_argument("--data", help=f"with --against: {_DATA_HELP}")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL", help="with --against: bind an RTS source path to a local file")
    ns = parser.parse_args(list(argv))
    if ns.against:
        return _compare_trades_main(ns)

    # Imported lazily: the service pulls in pandas, which dominates startup.
    from dataclasses import asdict

    from photontest.app_services.services.trade_import import load_trade_csv

    try:
        imported = load_trade_csv(
            ns.path,
            format_type=ns.format_type,
            initial_capital=ns.initial_capital,
            name=ns.name,
        )
    except (FileNotFoundError, ValueError) as exc:
        # Caller-side problems (missing file, empty CSV, unrecognised header) deserve a
        # plain message rather than a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2

    # Persist by default, because the removed v1 GUI's /import page this replaces did
    # (it called `import_store.save`) and later analysis reads from that
    # store. A CLI that only printed would have quietly dropped the capability it exists to
    # preserve.
    # Sanitise BEFORE persisting, not just before printing. `atomic_write_json` keeps
    # Python's default allow_nan=True, so an all-winning import (infinite profit factor)
    # would write a literal `Infinity` into the store — invalid JSON that any strict reader
    # rejects later, long after the import looked successful.
    import math

    def _finite(obj):
        if isinstance(obj, float) and not math.isfinite(obj):
            return None
        if isinstance(obj, dict):
            return {k: _finite(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_finite(v) for v in obj]
        return obj

    imported.metrics = _finite(imported.metrics)

    stored_id = None
    if not ns.no_save:
        from photontest.app_services.services.import_store import ImportStore

        try:
            stored_id = ImportStore().save(imported)
        except OSError as exc:
            # A failed save must not discard the analysis the user already paid for.
            print(f"warning: could not persist import: {exc}", file=sys.stderr)

    if ns.json:
        payload = _finite(asdict(imported))
        payload["stored_id"] = stored_id
        print(json.dumps(payload, indent=2, default=str, allow_nan=False))
        return 0

    start, end = imported.date_range
    print(f"{imported.name}  [{imported.format_detected}]")
    print(f"  trades      : {imported.trade_count}")
    if imported.unread:
        print(f"  left out    : {sum(imported.unread.values())} rows ({', '.join(f'{why}: {rows}' for why, rows in imported.unread.items())})")
    if sideless := sum(not trade["side"] for trade in imported.trades):
        print(f"  no side     : {sideless} trades do not say long or short")
    print(f"  strategies  : {len(imported.strategies)} ({', '.join(imported.strategies)})")
    print(f"  symbols     : {len(imported.symbols)}")
    print(f"  date range  : {start} to {end}")
    print(f"  capital     : {imported.initial_capital:,.2f}")
    if stored_id:
        print(f"  saved as    : {stored_id}")
    if imported.metrics:
        print("  metrics:")
        for key, value in imported.metrics.items():
            formatted = f"{value:,.4f}" if isinstance(value, float) else value
            print(f"    {key:<24} {formatted}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
