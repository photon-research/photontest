#!/usr/bin/env python3
"""Check RTS compatibility without running backtests or reading price bars.

Run with the project venv, from any directory. By default regenerate the Markdown
report; --check is read-only and compares tracked scripts with the committed
baselines. After reviewing changed outcomes, --update-known-gaps refreshes both.
Private evidence is discovered locally but never enters the regression baseline.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
from multiprocessing import get_context
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photontest.rts_check import RtsDiagnostic, check_rts  # noqa: E402

STATUSES = ("accepted", "refused-by-design", "refused-gap", "data-missing")
GAPS_PATH = Path("tests/rts_scoreboard_known_gaps.txt")
REPORT_PATH = Path("docs/reference/RTS_SCOREBOARD.generated.md")
_ACCEPTED_START = "<!-- tracked-accepted:start -->"
_ACCEPTED_END = "<!-- tracked-accepted:end -->"
# check_rts currently folds importer refusals into script.error (rts_check.note_code).
# Match only these existing refusal messages, never every script.error. Sources:
# rts_import's ExcludeIf, intraday Benchmark and intraday S.Equity refusals;
# realtest_strategy_elements' explicit unsupported GreedyScoring entry.
DESIGN_REFUSALS = {
    "script.error": (
        "ExcludeIf is refused: evaluated on the last bar, it would select earlier history using future prices (look-ahead)",
        "Intraday Benchmark execution is not imported: it would size from the entry-bar close",
        "S.Equity and Combined(S.Equity) in a formula on intraday bars are not imported: they would read later bars",
        "GreedyScoring' is NOT applied by this importer because it has no exact end-to-end Photon execution mapping",
        # Native parse rule: "reserved syntax elements cannot be used as item names"
        # (receipt tests/fixtures/realtest_ws_lang/runtime45/investment_owner_false/native/parse).
        "RealTest user item name must use letters, digits, dots and underscores",
        "is the name of a built-in variable or function; choose another name",
        # Native parse rule for MarkToMarket, QtyRound and the like in Settings
        # (receipt tests/fixtures/realtest_ws_lang/runtime45/investment_raw_false/native/parse).
        "this is a strategy element, not a Settings item: unrecognized setting name",
        # Unsound to guess: RealTest reads `not C > 3` as `(not C) > 3`, Photon formulas as
        # `not (C > 3)` (receipt tests/fixtures/realtest_controls/wave_v/not_precedence).
        "RealTest `not` applies to the next item only",
        # PhotonTest rule: an Optimize with nothing to vary stops (native runs the defaults once; OptimizeMode: Defaults).
        "Nothing to optimize: every parameter has one value",
    ),
    # The importer reports the ExcludeIf refusal under data.error (it is an Import setting).
    "data.error": (
        "ExcludeIf is refused: evaluated on the last bar, it would select earlier history using future prices (look-ahead)",
    ),
}
# A refusal of a script that native RealTest itself rejects matches RealTest (beside-script native-outcome.json).
NATIVE_REFUSED = {"refused", "rejected_or_failed", "native_parse_rejected"}
# Native evidence that records the workflow a script was run in; other scripts are checked as Test,
# or as Scan when they define a Scan section and no strategy.
EVIDENCE_MODES = {"orders", "optimize"}


@dataclass(frozen=True)
class Result:
    path: str
    status: str
    codes: tuple[str, ...]
    native_outcome: str | None = None
    messages: tuple[str, ...] = ()  # normalized messages of the errors that make a gap

    @property
    def private(self) -> bool:
        return self.path.startswith("private_realtest_evidence/")

    @property
    def corpus(self) -> str:
        return "/".join(self.path.split("/")[:1 if self.private else 3 if self.path.startswith("tests/") else 2])


def discover_scripts(root: Path, *, include_private: bool = True) -> list[str]:
    tracked = subprocess.run(["git", "ls-files", "-z"], cwd=root, check=True,
                             capture_output=True).stdout.decode("utf-8").split("\0")
    paths = set()
    for name in tracked:
        path = Path(name)
        parts = path.parts
        in_corpus = (len(parts) >= 4 and parts[:2] == ("tests", "fixtures")
                     and (parts[2] == "rts_syntax_native" or parts[2].startswith("realtest_")))
        # RealTest's own job output (artifacts/executed.rts and friends) is a copy, not an authored script.
        # So are the service's executed.rts (the authored script rewritten with job paths, an .rtd DataFile
        # and service settings; every one sits beside its authored script) and import-executed.rts.
        if "artifacts" in parts or path.name.casefold() in {"executed.rts", "import-executed.rts"}:
            continue
        if _native_job_copy(root, path):
            continue
        if path.suffix.casefold() == ".rts" and (in_corpus or parts[:2] == ("examples", "rts")):
            paths.add(name)
    private = root / "private_realtest_evidence"
    if include_private and private.is_dir():
        paths.update(path.relative_to(root).as_posix() for path in private.rglob("*")
                     if path.is_file() and path.suffix.casefold() == ".rts")
    return sorted(paths - include_fragments(root, paths))


def _native_job_copy(root: Path, path: Path) -> bool:
    """A native job folder's source.rts that repeats an authored script of the fixture folder byte for byte
    (the service's copy of the submitted script, checked without the fixture's data beside it)."""
    folder = root / path.parent
    if path.name.casefold() != "source.rts" or not any((folder / n).is_file() for n in ("job.json", "status.json")):
        return False
    body = (root / path).read_bytes()
    return any(other.suffix.casefold() == ".rts" and other.read_bytes() == body
               for other in folder.parent.iterdir() if other.is_file())


_INCLUDE_LINE = re.compile(r"^(?:Test|Scan|Orders)?Include\s*:\s*(.*?)\s*(?://.*)?$", re.I | re.M)


def include_fragments(root: Path, paths) -> set[str]:
    """Scripts another checked script includes: parts of that script, not standalone scripts."""
    fragments = set()
    for name in paths:
        text = (root / name).read_text(encoding="utf-8-sig", errors="replace")
        for match in _INCLUDE_LINE.finditer(text):
            target = re.sub(r"\?scriptpath\?", "", match.group(1).strip().strip('"'), flags=re.I)
            target = (Path(name).parent / target.replace("\\", "/").lstrip("/")).as_posix()
            if target in paths and target != name:
                fragments.add(target)
    return fragments


def _design_refusal(item: RtsDiagnostic) -> bool:
    return any(phrase.casefold() in item.message.casefold() for phrase in DESIGN_REFUSALS.get(item.code, ()))


def classify_diagnostics(diagnostics: list[RtsDiagnostic],
                         native_outcome: str | None = None) -> tuple[str, tuple[str, ...]]:
    errors = [item for item in diagnostics if item.severity == "error"]
    codes = tuple(sorted({item.code for item in errors}))
    if not errors:
        return "accepted", codes
    script_errors = [item for item in errors if not item.code.startswith("data.")]
    if not script_errors:
        return ("refused-by-design" if all(_design_refusal(item) for item in errors) else "data-missing"), codes
    if native_outcome in NATIVE_REFUSED or all(_design_refusal(item) for item in script_errors):
        return "refused-by-design", codes
    return "refused-gap", codes


def normalize_message(message: str) -> str:
    """Group key for a refusal: first line, with item paths, quoted names, paths and numbers stripped."""
    text = message.strip().splitlines()[0] if message.strip() else ""
    text = re.sub(r"^[^\s:]+:\s", "<item>: ", text)
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "<name>", text)
    text = re.sub(r"(?<!\S)(?:[A-Za-z]:|~|\.{1,2})?[/\\]\S*|\S*\\\S*", "<path>", text)
    text = re.sub(r"\b(S|T|M)\.[A-Za-z_]\w*", r"\1.<name>", text)
    return re.sub(r"\d+(?:\.\d+)?", "<n>", text)


def gap_messages(diagnostics: list[RtsDiagnostic]) -> tuple[str, ...]:
    errors = [item for item in diagnostics if item.severity == "error" and not item.code.startswith("data.")]
    return tuple(sorted({normalize_message(item.message) for item in errors if not _design_refusal(item)}))


def script_mode(path: Path) -> str:
    evidence = path.parent / "native_evidence.json"
    if evidence.is_file():
        mode = json.loads(evidence.read_text(encoding="utf-8")).get("mode")
        if mode in EVIDENCE_MODES:
            return mode
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    if (re.search(r"^\s*Scan\s*:", text, re.I | re.M)
            and not re.search(r"^\s*(?:Strategy|Benchmark)\s*:", text, re.I | re.M)):
        return "scan"
    return "test"


def native_outcome(path: Path) -> str | None:
    """The recorded native outcome of a folder's authored case.rts (not its Include fragments)."""
    if path.name != "case.rts":
        return None
    outcome = path.parent / "native-outcome.json"
    if outcome.is_file():
        return json.loads(outcome.read_text(encoding="utf-8")).get("native_outcome")
    # A native parse job that failed on a located script error ("Error in ... line N col M: ...").
    parse = path.parent / "native" / "parse" / "status.json"
    if parse.is_file():
        status = json.loads(parse.read_text(encoding="utf-8"))
        if status.get("status") == "failed" and re.search(r"Error in .+ line \d+ col \d+: ", status.get("error") or ""):
            return "native_parse_rejected"
    return None


def write_synthetic_data(folder: Path) -> Path:
    """Only the schema is read by -check; no need to materialize a price panel."""
    path = folder / "scoreboard-bars.csv"
    path.write_text("Date,Time,Symbol,Open,High,Low,Close,Volume,funding_rate\n"
                    "2025-01-06,00:00,AAA,100,101,99,100,1000,0\n", encoding="utf-8")
    return path


def default_timeframe(text: str) -> str:
    """The synthetic default data's bar size: hourly, or the script's own minute bars when its Settings say
    ``BarSize: N-Minute``. Dataset reads (StoreValue) need the test clock to be the data's bars, so a 10-minute
    example on hourly default data would be refused although it checks clean on its own data."""
    settings = False
    for line in text.splitlines():
        if line and not line[0].isspace() and not line.lstrip().startswith("//"):
            settings = line.split("//")[0].strip().casefold() == "settings:"
            continue
        match = re.match(r"\s+BarSize:\s*(\d+)-Minute\b", line, re.I) if settings else None
        if match:
            return f"{int(match.group(1))}m"
    return "1h"


def check_script(task: tuple[str, str, str]) -> Result:
    root, relative, default = task
    path = Path(root) / relative
    # import_rts uses this explicit default ONLY if the composed script authors
    # neither Import nor Settings DataFile. Missing authored files stay missing.
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    # {{resource:NAME}} is the native service's transport binding for a beside-script file; the
    # service and the corpus tests substitute the file name, so the check does too.
    bound = re.sub(r"\{\{resource:([^{}]+)\}\}", r"\1", text)
    try:
        diagnostics = check_rts(path, mode=script_mode(path), source_text=bound if bound != text else None,
                                data={"kind": "csv", "path": default, "timeframe": default_timeframe(bound)})
        # An authored Include the fixture does not hold is a missing input, not a script refusal.
        diagnostics = [replace(item, code="data.include_missing") if item.message.startswith("Include file not found")
                       else item for item in diagnostics]
    except Exception as exc:  # noqa: BLE001 - report checker failures per file; never mark accepted
        diagnostics = [RtsDiagnostic(relative, 1, 1, 1, 1, "error",
                                     f"script.checker_exception.{type(exc).__name__}", str(exc))]
    outcome = native_outcome(path)
    status, codes = classify_diagnostics(diagnostics, outcome)
    return Result(relative, status, codes, outcome,
                  gap_messages(diagnostics) if status == "refused-gap" else ())


def run_scoreboard(root: Path = ROOT, *, include_private: bool = True,
                   workers: int = 4) -> tuple[list[Result], float]:
    if not 1 <= workers <= 4:
        raise ValueError("workers must be between 1 and 4")
    started = time.monotonic()
    paths = discover_scripts(root, include_private=include_private)
    with TemporaryDirectory(prefix="rts-scoreboard-") as temporary:
        default = write_synthetic_data(Path(temporary))
        tasks = [(str(root), name, str(default)) for name in paths]
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            results = list(pool.map(check_script, tasks, chunksize=16))
    return results, time.monotonic() - started


def native_refused(results: list[Result]) -> int:
    return sum(row.native_outcome == "accepted" and row.status != "accepted" for row in results)


def native_rejected_accepted(results: list[Result]) -> list[str]:
    return [row.path for row in results if row.native_outcome in NATIVE_REFUSED and row.status == "accepted"]


def console_summary(results: list[Result], elapsed: float) -> str:
    counts = Counter(row.status for row in results)
    return (f"RTS scoreboard: {len(results)} files; "
            + ", ".join(f"{status}={counts[status]}" for status in STATUSES)
            + f"; natively accepted refused={native_refused(results)}; {elapsed:.2f}s")


def render_report(results: list[Result], *, elapsed: float) -> str:
    by_corpus = defaultdict(Counter)
    for row in results:
        by_corpus[row.corpus][row.status] += 1
    totals = Counter(row.status for row in results)
    lines = ["# RTS compatibility scoreboard", "", "Generated by `tools/rts_scoreboard.py`.", "",
             "Schema-only `check_rts` results; these counts do not claim runtime or native parity.",
             "All tracked `.rts` files (case-insensitive suffix) in `tests/fixtures/rts_syntax_native`,",
             "`tests/fixtures/realtest_*` and `examples/rts` are checked. No sampled subset.",
             "Local `private_realtest_evidence/**` scripts are included when present; private paths",
             "are excluded from the committed known-gap and accepted baselines.",
             "The synthetic default is used only when the composed script has no authored source.",
             "Unavailable authored sources are reported as data-missing; no path rebinding is attempted.", "",
             f"Files checked: **{len(results)}**. Runtime: **{elapsed:.2f}s** (maximum four processes).", "",
             f"Natively accepted scripts refused by PhotonTest: **{native_refused(results)}**.",
             "This includes all refusal categories, including data-missing, for `case.rts` scripts beside a",
             "`native-outcome.json` with `native_outcome: accepted`.", "",
             "Scripts native RealTest rejects but PhotonTest's schema-only check accepts (some native",
             "rejections are about the data, which this check does not read): "
             f"**{len(native_rejected_accepted(results))}**" + "".join(
                 f"\n- `{path}`" for path in native_rejected_accepted(results) if not path.startswith("private_")), "",
             "| Corpus | Accepted | Refused by design | Refused gap | Data missing |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for corpus, counts in sorted(by_corpus.items()):
        lines.append(f"| {corpus} | " + " | ".join(str(counts[s]) for s in STATUSES) + " |")
    lines.extend(["| **Total** | " + " | ".join(str(totals[s]) for s in STATUSES) + " |", "",
                  "## Classification", "",
                  "Errors take precedence over warnings. Any unrecognized script error makes a gap;",
                  "otherwise an allowlisted script refusal is by design; errors exclusively in `data.*`",
                  "are data-missing unless every one is an allowlisted refusal. Each refusal code counts at most once per file.",
                  "Exceptions escaping the checker are gaps under `script.checker_exception.<type>`.",
                  "A refusal of a `case.rts` whose beside-script `native-outcome.json` records a native",
                  "rejection (" + ", ".join(f"`{value}`" for value in sorted(NATIVE_REFUSED)) + "), or whose",
                  "`native/parse/status.json` failed on a located script error, matches RealTest",
                  "and counts as by design. Each script is checked in the workflow its `native_evidence.json`",
                  "records (Orders, Optimize); otherwise as Scan when it has a Scan section and no strategy, else",
                  "as Test. Native service job copies (`executed.rts`, `import-executed.rts`, and a job folder's",
                  "`source.rts` that repeats an authored script of the fixture folder) are not checked,",
                  "nor are Include fragments (a script another checked script includes is checked as part of it).",
                  "An authored Include the fixture does not hold makes the script data-missing (`data.include_missing`).", "",
                  "The checker currently emits broad `script.error` codes. Only these explicit existing",
                  "refusal message fragments under these codes count as deliberate refusals:", ""])
    lines.extend(f"- `{code}`: {phrase}" for code, phrases in DESIGN_REFUSALS.items() for phrase in phrases)
    for title, subset in (("Top 15 refusal codes", [r for r in results if r.status != "accepted"]),
                          ("Top 15 gap codes", [r for r in results if r.status == "refused-gap"])):
        counts = Counter(code for row in subset for code in row.codes)
        lines.extend(["", f"## {title}", "", "| Code | Files | Example |", "| --- | ---: | --- |"])
        for code, count in sorted(counts.items(), key=lambda pair: (-pair[1], pair[0]))[:15]:
            example = next(row.path for row in subset if code in row.codes)
            # Do not publish owner script names in a generated tracked artifact.
            if example.startswith("private_realtest_evidence/"):
                example = "private_realtest_evidence/(local script)"
            lines.append(f"| `{code}` | {count} | `{example}` |")
    gaps = [row for row in results if row.status == "refused-gap"]
    groups = Counter(message for row in gaps for message in row.messages)
    lines.extend(["", "## Gap message groups", "",
                  "Every refused-gap script grouped by the normalized messages of the errors that make it a gap",
                  "(first line; item paths, quoted names, file paths and numbers stripped). A script with",
                  "several such messages counts in each group.", "",
                  "| Message | Files | Example |", "| --- | ---: | --- |"])
    for message, count in sorted(groups.items(), key=lambda pair: (-pair[1], pair[0])):
        example = next(row.path for row in gaps if message in row.messages)
        if example.startswith("private_realtest_evidence/"):
            example = "private_realtest_evidence/(local script)"
        lines.append(f"| {message.replace('|', chr(92) + '|')} | {count} | `{example}` |")
    lines.extend(["", "## Regression baseline", "",
                  "`--check` compares gaps and their codes with `tests/rts_scoreboard_known_gaps.txt`.",
                  "The accepted paths below also detect regressions into deliberate refusal or missing data.",
                  "After reviewing changes, run `python tools/rts_scoreboard.py --update-known-gaps`",
                  "to refresh both baselines. Private scripts never gate this comparison.", "",
                  "<details><summary>Tracked accepted scripts (regression baseline)</summary>", "",
                  _ACCEPTED_START, "```text"])
    lines.extend(row.path for row in results if row.status == "accepted" and not row.private)
    lines.extend(["```", _ACCEPTED_END, "", "</details>", ""])
    return "\n".join(lines)


def accepted_paths(report: str) -> set[str]:
    block = report.split(_ACCEPTED_START, 1)[1].split(_ACCEPTED_END, 1)[0]
    return {line for line in block.splitlines() if line and not line.startswith("```")}


def baseline_issues(results: list[Result], gaps_path: Path, report_path: Path) -> list[str]:
    known = {}
    for line in gaps_path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            path, codes = line.split("\t", 1)
            known[path] = tuple(codes.split(","))
    rows = {row.path: row for row in results if not row.private}
    accepted = accepted_paths(report_path.read_text(encoding="utf-8"))
    issues = []
    for path in sorted(accepted & rows.keys()):
        if rows[path].status != "accepted":
            issues.append(f"Previously accepted: {path} -> {rows[path].status} ({','.join(rows[path].codes)})")
    for path, row in sorted(rows.items()):
        if row.status == "refused-gap":
            if path not in known:
                issues.append(f"New gap: {path} ({','.join(row.codes)})")
            elif row.codes != known[path]:
                issues.append(f"Gap codes changed: {path} ({','.join(row.codes)})")
        elif path in known:
            issues.append(f"Known gap now {row.status}: {path}; update the known-gaps list after review")
    issues.extend(f"Known gap removed: {path}; update the known-gaps list after review"
                  for path in sorted(known.keys() - rows.keys()))
    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="compare baselines without writing files")
    mode.add_argument("--update-known-gaps", action="store_true", help="refresh report and tracked gap list after review")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--tracked-only", action="store_true", help="exclude optional local private evidence")
    args = parser.parse_args(argv)
    rows, elapsed = run_scoreboard(include_private=not args.tracked_only, workers=args.workers)
    print(console_summary(rows, elapsed))
    if args.check:
        issues = baseline_issues(rows, ROOT / GAPS_PATH, ROOT / REPORT_PATH)
        for issue in issues:
            print(issue)
        return int(bool(issues))
    (ROOT / REPORT_PATH).write_text(render_report(rows, elapsed=elapsed), encoding="utf-8")
    if args.update_known_gaps:
        lines = ["# Tracked refused-gap scripts: path<TAB>comma-separated error codes.",
                 "# Refresh after reviewing outcomes: python tools/rts_scoreboard.py --update-known-gaps"]
        lines.extend(f"{row.path}\t{','.join(row.codes)}" for row in rows
                     if row.status == "refused-gap" and not row.private)
        (ROOT / GAPS_PATH).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
