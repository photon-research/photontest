"""`photontest share rerun ID`: download a shared script and run it here, next to the numbers on the page.

A shared script comes from a stranger. It runs only when it writes no files of its own (`Save...As`, `ResultsFile`,
`SaveChartsTo`; a Test run writes nothing else), and only into ``~/PhotonTest/shared/<id>/``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Sequence

from photontest import share

_DATA_LINE = re.compile(r"^\s*DataFile\s*:\s*(.+?)\s*(?://.*)?$", re.IGNORECASE | re.MULTILINE)


def shared_dir() -> Path:
    return Path.home() / "PhotonTest" / "shared"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest share rerun",
        description="Download the script of a shared page into ~/PhotonTest/shared/ID and run it on this computer "
                    "(Rust core), then show your numbers next to the page's.")
    parser.add_argument("id", help="the page id: the last part of photonresearch.dev/r/ID")
    parser.add_argument("--bind", action="append", default=[], metavar="SOURCE=LOCAL",
                        help="bind a data file the script names to your own copy; may be repeated")
    parser.add_argument("--data", help="your dataset, for a script that names no data of its own")
    parsed = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    share_id = parsed.id.rstrip("/").rsplit("/", 1)[-1]
    try:
        payload = share.fetch(share_id)
    except share.ShareError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    script = payload.get("script")
    if not script:
        print("error: this page has no script; the person who shared it did not include one.", file=sys.stderr)
        return 2
    folder = shared_dir() / share_id
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(script["name"]).name) or "script.rts"
    path = folder / (name if name.lower().endswith(".rts") else f"{name}.rts")
    shared = script["text"].encode("utf-8")  # bytes as shared: line ends stay as they were
    if path.is_file() and path.read_bytes() != shared:
        print(f"error: you changed {path}; run it with photontest -test {path} --core rust_only, or delete it to "
              "download the shared script again.", file=sys.stderr)
        return 2
    path.write_bytes(shared)
    print(f"Script: {path}")
    writes = share.saved_files(path, script["text"], parsed.bind)
    if writes:
        print(f"error: this script saves files ({', '.join(writes)}), and it comes from someone else, so "
              f"it was not run. Read it, remove those lines, then run: photontest -test {path} --core rust_only",
              file=sys.stderr)
        return 2
    binds = list(parsed.bind)
    for raw in _DATA_LINE.findall(script["text"]):
        value = raw.strip().strip('"')
        if any(item.split("=", 1)[0] == value for item in binds):
            continue
        local = _quickstart_prices(folder) if Path(value).name == _quickstart_file() else None
        if local is not None:
            binds.append(f"{value}={local}")
        elif not (Path(value).is_absolute() and Path(value).exists()) and not (folder / value).exists():
            print(f"error: the script reads {value}, which was not shared. Get the file, then run:\n"
                  f"  photontest share rerun {share_id} --bind '{value}=/path/to/your/file'", file=sys.stderr)
            return 2
    from photontest.cli import main as photontest_main

    output = folder / "results"
    argv = ["-test", str(path), "--core", "rust_only", "--output", str(output)]
    for item in binds:
        argv += ["--bind", item]
    if parsed.data:
        argv += ["--data", parsed.data]
    if photontest_main(argv) != 0:
        return 2
    mine = share.build_payload(share.load(output))["metrics"]
    theirs = payload["metrics"]
    print("\n" + f"{'':16}{'Page':>10}{'Yours':>10}")
    for label, key, kind in (("Annual return", "annual_return", "pct"), ("Worst drop", "max_drawdown", "pct"),
                             ("Sharpe ratio", "sharpe", "num"), ("Trades", "trades", "int")):
        print(f"{label:16}{_format(theirs.get(key), kind):>10}{_format(mine.get(key), kind):>10}")
    print(f"\nPeriod on the page {payload['period']['first']} to {payload['period']['last']}; newer data or another "
          f"PhotonTest version can move the numbers a little. Results: {output}")
    return 0


def _quickstart_file() -> str:
    from photontest import quickstart

    return Path(quickstart.DATA_FILE).name


def _quickstart_prices(folder: Path) -> Path:
    """The quickstart's free ETF prices: this computer's copy, or a fresh download into the rerun folder."""
    from photontest import quickstart
    from photontest.quickstart import data

    mine = quickstart.scripts_dir() / quickstart.DATA_FILE
    if mine.is_file():
        return mine
    target = folder / quickstart.DATA_FILE
    if not target.is_file():
        data.require_parquet()
        print("Downloading the quickstart's free daily ETF prices from Yahoo Finance (about 10 seconds)...")
        target.parent.mkdir(parents=True, exist_ok=True)
        data.download(target)
    return target


def _format(value, kind: str) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%" if kind == "pct" else f"{value:.2f}" if kind == "num" else f"{int(value):,}"
