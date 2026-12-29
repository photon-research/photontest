"""Share a backtest by link: the page data, what goes out, and the calls to the share service.

The page lives at ``https://photonresearch.dev/r/<id>``. Nothing leaves the computer until the caller uploads: the
command line asks first, PhotonDesk shows a dialog, and the MCP tool needs the digest of a preview. The service keeps
only a hash of the private token that ``upload`` returns; the token is saved here so ``update`` and ``delete`` work.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from photontest.metrics.calculator import bar_table, calendar_periods_per_year, stored_row
from photontest.result_helpers import dated_trades, result_row_kind, strategy_answer
from photontest.utils.atomic_io import write_private

SCHEMA_VERSION = 1
DEFAULT_URL = "https://photonresearch.dev"
URL_ENV = "PHOTONTEST_SHARE_URL"
STORE_ENV = "PHOTONTEST_SHARE_STORE"
# A file of names that must never go out (one per line, a pattern or plain text, # for comments).
BLOCKLIST_ENV = "PHOTONTEST_SHARE_BLOCKLIST"
# The service refuses anything bigger (share_service/worker.js keeps the same numbers).
LIMITS = {"body_bytes": 256_000, "card_bytes": 150_000, "script_bytes": 100_000, "title": 100, "points": 1500, "years": 80,
          "strategies": 50, "settings": 30, "label": 40, "value": 120, "top": 10, "data_files": 20}
HIDDEN = "•••"
# With hidden symbols only these settings go out: free-text settings and parameters can name a symbol.
_SAFE_WHEN_HIDDEN = {"barsize", "startdate", "enddate", "calendar", "accounttype", "idlecash", "interest"}
# What a page says of a run with IdleCash that has no script to show it.
_INTEREST = [("Interest", "on unused cash, part of the return")]
# Backtest settings that name an amount of money: left out, as the chart shows growth of 100.
_AMOUNT_KEYS = re.compile(r"^(account|starting|initial|start)?(size|capital|equity|cash|balance)$", re.IGNORECASE)
# A setting whose value is a full path goes out as the file name only.
_ABSOLUTE_PATH = re.compile(r"^(~|/|[A-Za-z]:[\\/]|\\\\)")
# A file path inside someone's home folder: the user name is cut, the rest stays readable.
# Windows and Mac names may hold a space: there, all up to the next slash is the name.
_HOME_PATH = re.compile(r"((?:/Users/|[A-Za-z]:\\Users\\)[^/\\\r\n\"']+(?=[/\\])|(?:/home/|/Users/|[A-Za-z]:\\Users\\)[^/\\\s\"']+)")
# Script lines that write files. ``rerun`` refuses a downloaded script that has one.
WRITES_FILES = re.compile(r"^\s*(Save\w*As|ResultsFile|SaveChartsTo)\s*:", re.IGNORECASE | re.MULTILINE)
_WRITE_KEY = re.compile(r"^(save\w*as|resultsfile|savechartsto)$", re.IGNORECASE)


class ShareError(Exception):
    """A share that cannot be made, or an answer from the service that says why it refused."""


@dataclass
class ShareSource:
    """What a result folder, script run, Desk run or MCP run holds, before it becomes page data."""

    title: str
    equity: pd.Series  # account value per bar, or its growth of 100 without deposits and withdrawals; DatetimeIndex
    start: float | None = None  # what ``equity`` grew from, when that is not its first value
    added: bool = False  # the returns add up instead of compounding
    percentages: str | None = None  # what the percentages are of, when that is not the account
    trades: pd.DataFrame | None = None  # strategy, symbol, side, entry_time, exit_time, entry_price, exit_price, pnl
    metrics: dict[str, float | int | None] = field(default_factory=dict)  # the engine's own numbers, when known
    strategies: list[dict[str, Any]] = field(default_factory=list)
    settings: list[tuple[str, str]] = field(default_factory=list)
    benchmark: tuple[str, pd.Series, dict[str, float]] | None = None
    script_text: str | None = None
    script_name: str | None = None
    core_path: str | None = None
    kind: str = "backtest"
    version: str | None = None  # the PhotonTest that made the results, when it differs from this one
    no_script: str = ("these results have no script; share the script instead: photontest share my.rts "
                      "--with-script")


# --- loading --------------------------------------------------------------------------------------------------------


def load(path: str | Path, *, bind: Sequence[str] = (), data: str | None = None) -> ShareSource:
    """A results folder (from ``photontest -test --output`` or ``photontest quickstart``) or an ``.rts`` script,
    which is run first on the Rust core."""
    path = Path(path).expanduser()
    if path.is_file() and path.suffix.lower() == ".rts":
        return _run_script(path, bind=bind, data=data)
    if (path / "summary.json").is_file() and (path / "equity.csv").is_file():
        return _quickstart_folder(path)
    if (path / "equity.csv").is_file() and (path / "summary.csv").is_file():
        return _results_folder(path)
    raise ShareError(f"{path} is not a results folder or an .rts script. Share the folder that "
                     "`photontest -test SCRIPT --output DIR` or `photontest quickstart` wrote, or the script itself.")


def from_frames(equity: pd.Series, trades: pd.DataFrame | None = None, *, title: str,
                metrics: Mapping[str, Any] | None = None, strategies: Iterable[Mapping[str, Any]] = (),
                settings: Iterable[tuple[str, str]] = (), script_text: str | None = None,
                script_name: str | None = None, core_path: str | None = None) -> ShareSource:
    """Python API: share any result as an equity series (and optionally its trades)."""
    series = pd.Series(equity, dtype=float).dropna()
    series.index = pd.DatetimeIndex(series.index)
    return ShareSource(title=title, equity=series, trades=_trade_table(trades), metrics=dict(metrics or {}),
                       strategies=[dict(row) for row in strategies], settings=list(settings),
                       script_text=script_text, script_name=script_name, core_path=core_path)


def _result_file(folder: Path, name: str) -> Path:
    """`-test` writes its own file as photontest_<name> when the script exports one with the plain name; a later run
    without that export writes <name> again, so the newer of the two is this run's."""
    own, plain = folder / f"photontest_{name}", folder / name
    if own.is_file() and (not plain.is_file() or own.stat().st_mtime >= plain.stat().st_mtime):
        return own
    return plain


def _real_prices(trades: pd.DataFrame | None) -> None:
    """Refuse trades on simulated history: the shared page has no place that would say so."""
    if trades is not None and "simulated" in trades and trades["simulated"].eq(True).any():
        raise ShareError("this result has trades on simulated history (LongHistory: True), which a shared page cannot mark. Take the line "
                         "out, or start the test after the simulated days, and share that result.")


def from_run(run: Mapping[str, Any], *, title: str, script_name: str | None = None) -> ShareSource:
    """A PhotonDesk run, or an MCP run in the same shape: ``metrics`` (CAGR a fraction, MaxDD a percent),
    ``equity_series`` ``{dates, curves}`` with the book as ``Combined``, ``trades`` (dates as bar numbers),
    optional ``strategy_metrics`` and, for a script run, ``source_text``."""
    series = run.get("equity_series") or {}
    dates = pd.DatetimeIndex(pd.to_datetime(list(series.get("dates") or [])))
    curves = series.get("curves") or {}
    if not (curves.get("Combined") or curves.get("Portfolio")):
        raise ShareError("this run has no equity curve to share")

    def curve(values: Sequence[Any]) -> pd.Series:
        size = min(len(values), len(dates))
        return pd.Series(np.asarray(values[:size], dtype=float), index=dates[:size])

    benchmark = next(((str(name).split(":", 1)[-1].strip() or "Benchmark", curve(values), {})
                      for name, values in curves.items() if str(name).lower().startswith("benchmark") and values), None)
    m = run.get("metrics") or {}
    book = stored_row(series, start=_number(m.get("Initial Capital")))
    metrics = {"annual_return": _number(m.get("CAGR")), "max_drawdown": _number(m.get("MaxDD"), 0.01),
               "sharpe": _number(m.get("Sharpe")), "sortino": _number(m.get("Sortino")), "trades": _count(m.get("Trades"))}
    trades = pd.DataFrame(dated_trades([trade for trade in run.get("trades") or []  # a tracker's are not the account's
                                        if not trade.get("is_tracker") and trade.get("account_participating") is not False], dates))
    _real_prices(trades)
    rows = [row for row in run.get("strategy_metrics") or []
            if isinstance(row, Mapping) and result_row_kind(row) == "strategy"]
    strategies = [{"name": str(row.get("name", "")), "trades": _count(row.get("Trades")),
                   "annual_return": _number(row.get("CAGR")), "max_drawdown": _number(row.get("MaxDD"), 0.01),
                   "sharpe": _number(row.get("Sharpe"))} for row in rows] if len(rows) > 1 else []
    text = run.get("source_text")
    words = strategy_answer(rows, series.get("strategy_percent") or {})["percentages"]
    return ShareSource(title=title, equity=curve(bar_table(book)["growth"] * 100), start=100.0,
                       added=book.get("realtest_compounded") is False, trades=_trade_table(trades), metrics=metrics,
                       percentages=words.removeprefix("percentages are ") if "allocation" in words else None,
                       strategies=strategies, benchmark=benchmark, script_text=text,
                       script_name=script_name, settings=script_settings(text) if text else _INTEREST * ("Interest" in m))


def _results_folder(folder: Path) -> ShareSource:
    table = pd.read_csv(_result_file(folder, "equity.csv"))
    value = "growth" if "growth" in table else "equity"  # an older folder has no growth
    equity = pd.Series(table[value].to_numpy(dtype=float), index=pd.DatetimeIndex(pd.to_datetime(table["time"])))
    summary = pd.read_csv(_result_file(folder, "summary.csv"))
    book = summary[summary["role"] == "book"]
    metrics: dict[str, Any] = {}
    if len(book):
        row = book.iloc[0]
        metrics = {"annual_return": _number(row.get("annual_return_pct"), 0.01),
                   "max_drawdown": _number(row.get("max_drawdown_pct"), 0.01),
                   "sharpe": _number(row.get("sharpe")), "sortino": _number(row.get("sortino")),
                   "trades": _count(row.get("trades"))}
    strategies = [{"name": str(row["result"]), "trades": _count(row.get("trades")),
                   "annual_return": _number(row.get("annual_return_pct"), 0.01),
                   "max_drawdown": _number(row.get("max_drawdown_pct"), 0.01), "sharpe": _number(row.get("sharpe"))}
                  for _, row in summary[summary["role"] == "strategy"].iterrows()
                  if result_row_kind(str(row["result"])) == "strategy"]
    trades_file = _result_file(folder, "trades.csv")
    trades = pd.read_csv(trades_file) if trades_file.is_file() else None
    _real_prices(trades)
    of = summary["percentages"].dropna().unique() if "percentages" in summary else ()
    return ShareSource(title=folder.name, equity=equity, start=100.0 if value == "growth" else None,
                       added="annual_counts" in summary and str(summary["annual_counts"].iloc[0]).startswith("added"),
                       percentages=", or ".join(of) or None, trades=_trade_table(trades), metrics=metrics, strategies=strategies,
                       settings=_INTEREST * ("interest" in summary))


def _quickstart_folder(folder: Path) -> ShareSource:
    from photontest import quickstart

    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if summary.get("made_up"):
        raise ShareError("these results come from made-up prices (photontest quickstart --offline); they say nothing "
                         "about markets. Run photontest quickstart without --offline, then share that folder.")
    table = pd.read_csv(folder / "equity.csv", index_col=0, parse_dates=True)
    book = summary.get("book") or {}
    metrics = {name: book.get(name) for name in ("annual_return", "max_drawdown", "sharpe", "trades")}
    benchmark = None
    if "spy" in table:
        spy = summary.get("spy") or {}
        benchmark = ("SPY", table["spy"].astype(float),
                     {name: spy[name] for name in ("annual_return", "max_drawdown", "sharpe") if name in spy})
    from photontest import __version__

    script = quickstart.SCRIPT.read_text(encoding="utf-8")
    made_by = str(summary.get("photontest_version") or __version__)
    trades = pd.read_csv(folder / "trades.csv") if (folder / "trades.csv").is_file() else None
    source = ShareSource(title=str(summary.get("book_name") or folder.name), equity=table["book"].astype(float),
                         trades=_trade_table(trades), metrics=metrics, settings=script_settings(script),
                         benchmark=benchmark, script_text=script, script_name=quickstart.SCRIPT_NAME,
                         core_path=summary.get("core_path"), version=made_by)
    if made_by != __version__:  # this PhotonTest ships a newer script than the one that made the report
        source.script_text, source.settings = None, []
        source.no_script = (f"this report was made by PhotonTest {made_by}; run photontest quickstart again to share "
                            "its script")
    return source


def _run_script(script: Path, *, bind: Sequence[str], data: str | None) -> ShareSource:
    import contextlib
    import sys
    import tempfile

    from photontest.cli import main as photontest_main
    from photontest.rts_import import _read_rts_text

    text = _read_rts_text(script)[0]
    writes = saved_files(script, text, bind)
    if writes:
        raise ShareError(f"{script.name} saves files of its own ({', '.join(writes)}), and sharing would run it "
                         "again; run it yourself with photontest -test SCRIPT --output DIR and share DIR")
    with tempfile.TemporaryDirectory(prefix="photontest-share-") as output:
        argv = ["-test", str(script), "--core", "rust_only", "--no-trial-log", "--output", output]
        for item in bind:
            argv += ["--bind", item]
        if data:
            argv += ["--data", data]
        with contextlib.redirect_stdout(sys.stderr):  # stdout may be an MCP channel
            finished = photontest_main(argv) == 0
        if not finished:
            raise ShareError(f"the backtest of {script.name} did not finish (see above); nothing was uploaded")
        source = _results_folder(Path(output))
    source.title, source.script_name, source.script_text = script.stem, script.name, text
    source.settings, source.core_path = script_settings(text), "rust"
    return source


def saved_files(script: Path, text: str, bind: Sequence[str] = ()) -> list[str]:
    """The settings with which a script writes files of its own (``Save...As``, ``ResultsFile``, ``SaveChartsTo``):
    any such line in the text, and any in the parsed script, so included files count. A script that does not parse
    gets the text check only (its run would stop at the same parse)."""
    keys = WRITES_FILES.findall(text)
    try:
        from photontest.cli import _parse_bindings
        from photontest.realtest_execution import _parse_rts_located

        authored, _ = _parse_rts_located(script, mode="test", file_bindings=_parse_bindings(bind) or None,
                                         source_text=text)
        keys += [key for key, value in authored.source_model.execution_settings.raw_fields.items() if value]
    except Exception:  # noqa: BLE001 - the text check above still applies
        pass
    return sorted({key for key in keys if _WRITE_KEY.match(key)})


def _trade_table(trades: pd.DataFrame | None) -> pd.DataFrame | None:
    if trades is None or not len(trades):
        return None
    table = trades.rename(columns={"entry_date": "entry_time", "exit_date": "exit_time"})
    for column in ("entry_time", "exit_time"):
        if column in table:
            table[column] = pd.to_datetime(table[column])
    return table


_SECTION = re.compile(r"^([A-Za-z]+):\s*(.*)$")
_PAIR = re.compile(r"^\s+([A-Za-z][\w.]*)\s*:\s*(.*?)\s*$")


def script_settings(text: str) -> list[tuple[str, str]]:
    """The ``Settings:`` and ``Parameters:`` lines of an .rts script, with file paths cut to their names and money
    amounts (account size, capital) left out."""
    pairs, section = [], None
    for raw in text.splitlines():
        line = raw.split("//", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw[:1].isspace():
            match = _SECTION.match(line)
            section = match.group(1) if match else None
            continue
        match = _PAIR.match(line)
        if section in {"Settings", "Parameters"} and match:
            key, value = match.groups()
            if section == "Settings" and (_AMOUNT_KEYS.match(key) or _WRITE_KEY.match(key)):
                continue
            if (re.search(r"(file|path|folder|dir)$", key, re.IGNORECASE) and ("/" in value or "\\" in value)
                    or _ABSOLUTE_PATH.match(value)):
                value = re.split(r"[\\/]", value.rstrip("/\\"))[-1]
            pairs.append((key, _HOME_PATH.sub("~", value)))
    return pairs


# --- the page data --------------------------------------------------------------------------------------------------


def build_payload(source: ShareSource, *, with_script: bool = False, hide_symbols: bool = False,
                  public: bool = False, title: str | None = None, theme: str = "paper") -> dict[str, Any]:
    """The exact JSON the service stores and the page shows."""
    from photontest import __version__

    if with_script and not source.script_text:
        raise ShareError(source.no_script)
    if theme not in THEMES:
        raise ShareError(f"the page look is one of {', '.join(THEMES)}, not {theme!r}")
    if with_script and hide_symbols:
        raise ShareError("--with-script shares the script, and the script names the symbols; "
                         "use one of --with-script and --hide-symbols")
    equity = _from_first_change(source.equity.dropna().astype(float))
    if len(equity) < 2 or (equity <= 0).any():
        raise ShareError("the equity curve needs at least two bars, all above zero")
    hide = _hider(source.trades) if hide_symbols else (lambda text: text)
    start = float(equity.iloc[0]) if source.start is None else source.start
    computed = _metrics(equity, start)
    metrics = {**computed, **{k: v for k, v in source.metrics.items() if v is not None and k in computed}}
    trades = _trade_summary(source.trades, equity, hide_symbols)
    metrics["trades"] = _count(source.metrics.get("trades")) if source.metrics.get("trades") is not None else (
        trades["count"] if trades else None)
    metrics["win_rate"] = trades["win_rate"] if trades else None
    keep = _thin(equity, LIMITS["points"])
    payload: dict[str, Any] = {
        "v": SCHEMA_VERSION,
        "kind": source.kind,
        "title": _cap(hide(title or ("Backtest" if hide_symbols else source.title)), LIMITS["title"]) or "Backtest",
        "made_with": {"photontest": source.version or __version__,
                      **({"core": source.core_path} if source.core_path else {})},
        "period": {"first": _day(equity.index[0]), "last": _day(equity.index[-1]), "bars": _bar_size(equity.index)},
        "metrics": {name: _round(value) for name, value in metrics.items()},
        "equity": {"t": [_day(stamp) for stamp in equity.index[keep]],
                   "v": [round(float(value), 3) for value in equity.iloc[keep] / start * 100]},
        "benchmark": None,
        "years": _years(equity, start, source.added),
        "strategies": [{"name": f"Strategy {number}" if hide_symbols else _cap(str(row.get("name", "")),
                                                                                  LIMITS["label"]),
                        **{k: _round(row.get(k)) for k in ("trades", "annual_return", "max_drawdown", "sharpe")}}
                       for number, row in enumerate(source.strategies[:LIMITS["strategies"]], start=1)],
        "trades": trades,
        "settings": [["Percentages", source.percentages]] * bool(source.percentages) + [[_cap(hide(key), LIMITS["label"]), _cap(hide(value), LIMITS["value"])]
                     for key, value in source.settings[:LIMITS["settings"] - 1]
                     if not hide_symbols or key.lower() in _SAFE_WHEN_HIDDEN],
        "script": None,
        "public": bool(public),
        "theme": theme,
    }
    if source.benchmark is not None:
        name, series, numbers = source.benchmark
        series = series.astype(float).reindex(equity.index).ffill().bfill()
        payload["benchmark"] = {"name": "Benchmark" if hide_symbols else _cap(name, LIMITS["label"]),
                                "v": [round(float(v), 3) for v in series.iloc[keep] / series.iloc[0] * 100],
                                "metrics": {**{k: _round(v) for k, v in _metrics(series).items()},
                                            **{k: _round(v) for k, v in numbers.items()}}}
        mine = equity.resample("D").last().dropna().pct_change()
        theirs = series.resample("D").last().dropna().pct_change()
        both = pd.concat([mine, theirs], axis=1).dropna()
        if len(both) > 2 and both.iloc[:, 1].var() > 0:
            payload["metrics"]["correlation"] = _round(both.iloc[:, 0].corr(both.iloc[:, 1]))
            payload["metrics"]["beta"] = _round(both.iloc[:, 0].cov(both.iloc[:, 1]) / both.iloc[:, 1].var())
        bench_years = {row["y"]: row["r"] for row in _years(series)}
        for row in payload["years"]:
            if row["y"] in bench_years:
                row["b"] = bench_years[row["y"]]
    if with_script:
        text = _HOME_PATH.sub("~", source.script_text or "")
        if len(text.encode("utf-8")) > LIMITS["script_bytes"]:
            raise ShareError(f"the script is too big to share (over {LIMITS['script_bytes'] // 1000} KB)")
        files = [value for key, value in script_settings(text) if key.lower() in {"datafile", "importfile"}]
        payload["script"] = {"name": _cap(source.script_name or "script.rts", LIMITS["label"]), "text": text,
                             "data_files": files[:LIMITS["data_files"]]}
    size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    if size > LIMITS["body_bytes"]:
        raise ShareError(f"the page data is {size // 1000} KB; the limit is {LIMITS['body_bytes'] // 1000} KB")
    _refuse_blocked(payload)
    return payload


def _blocklist_path() -> Path:
    if os.environ.get(BLOCKLIST_ENV):
        return Path(os.environ[BLOCKLIST_ENV]).expanduser()
    import platformdirs

    return Path(platformdirs.user_config_dir(appname="photontest", appauthor=False)) / "share_blocklist.txt"


def _refuse_blocked(payload: Mapping[str, Any]) -> None:
    """Stop the share when any text in it matches a line of the person's block list."""
    path = _blocklist_path()
    if not path.is_file():
        return
    patterns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            try:
                patterns.append(re.compile(line, re.IGNORECASE))
            except re.error:
                patterns.append(re.compile(re.escape(line), re.IGNORECASE))

    def texts(value: Any):
        if isinstance(value, str):
            yield value
        elif isinstance(value, Mapping):
            for key, item in value.items():
                yield str(key)
                yield from texts(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from texts(item)

    for text in texts(payload):
        for pattern in patterns:
            if found := pattern.search(text):
                raise ShareError(f"the page would contain {found.group(0)!r}, which is on your block list ({path}). "
                                 "Change the title, use --hide-symbols, or edit the list")


def _from_first_change(equity: pd.Series) -> pd.Series:
    """Start at the bar before the account first moves, so a flat warm-up does not count as invested time."""
    moved = np.flatnonzero(equity.to_numpy() != equity.iloc[0])
    return equity.iloc[max(int(moved[0]) - 1, 0):] if len(moved) else equity


def _metrics(equity: pd.Series, start: float | None = None) -> dict[str, float | None]:
    days = (equity.index[-1] - equity.index[0]).days
    growth = equity.iloc[-1] / (equity.iloc[0] if start is None else start)
    daily = equity.resample("D").last().dropna().pct_change().dropna()
    spread, year = daily.std(), math.sqrt(calendar_periods_per_year(daily.index))
    downside = math.sqrt(float((daily.clip(upper=0) ** 2).mean())) if len(daily) else 0.0
    peak = equity.cummax()
    # Longest time below the last high, in calendar days (a stretch still open at the end counts to the end).
    high_day = pd.Series(equity.index.where(equity >= peak), index=equity.index).ffill()
    longest = float((equity.index - pd.DatetimeIndex(high_day)).days.max())
    return {"annual_return": growth ** (365.25 / days) - 1 if days > 0 else None,
            "max_drawdown": float((1 - equity / peak).max()),
            "sharpe": float(daily.mean() / spread * year) if spread and spread > 0 else None,
            "sortino": float(daily.mean() / downside * year) if downside > 0 else None,
            "underwater_days": longest,
            "total_return": growth - 1}


def _thin(equity: pd.Series, limit: int) -> np.ndarray:
    """At most ``limit`` bars: the first, the last, and the highest and lowest bar of each stretch, so every peak and
    trough a reader would see on the full chart stays (a drop never looks smaller than it was)."""
    count = len(equity)
    if count <= limit:
        return np.arange(count)
    values = equity.to_numpy()
    trough = int(np.argmax(1 - values / np.maximum.accumulate(values)))
    peak = int(np.argmax(values[: trough + 1]))
    picks = {0, count - 1, peak, trough}  # the worst drop, whatever the stretches below keep
    for bucket in np.array_split(np.arange(1, count - 1), (limit - 4) // 2):
        if len(bucket):
            picks.update((int(bucket[np.argmax(values[bucket])]), int(bucket[np.argmin(values[bucket])])))
    return np.array(sorted(picks))


def _years(equity: pd.Series, start: float | None = None, added: bool = False) -> list[dict[str, Any]]:
    """Each year's and month's return: the growth over it, or its part of the ``start`` when the returns add up."""
    rows, previous = [], float(equity.iloc[0] if start is None else start)
    change = (lambda end, begin: (end - begin) / start) if added else (lambda end, begin: end / begin - 1)
    first, last = equity.index[0], equity.index[-1]
    for year, values in equity.groupby(equity.index.year):
        end = float(values.iloc[-1])
        row: dict[str, Any] = {"y": int(year), "r": _round(change(end, previous)), "m": [None] * 12}
        month_start = previous
        for month, month_values in values.groupby(values.index.month):
            month_end = float(month_values.iloc[-1])
            row["m"][int(month) - 1] = _round(change(month_end, month_start))
            month_start = month_end
        if (year == first.year and (first.month, first.day) > (1, 7)) or (
                year == last.year and (last.month, last.day) < (12, 24)):
            row["part"] = True
        rows.append(row)
        previous = end
    return rows[-LIMITS["years"]:]


def _trade_summary(trades: pd.DataFrame | None, equity: pd.Series, hide_symbols: bool) -> dict[str, Any] | None:
    if trades is None or not len(trades):
        return None
    pnl = pd.to_numeric(trades.get("pnl"), errors="coerce") if "pnl" in trades else pd.Series(dtype=float)
    side = trades["side"].astype(str).str.lower() if "side" in trades else pd.Series("long", index=trades.index)
    short = side.str.startswith("short") | side.isin(["-1", "sell"])
    summary: dict[str, Any] = {"count": int(len(trades)), "long": int((~short).sum()), "short": int(short.sum())}
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    summary["per_year"] = _round(len(trades) / years)
    summary["win_rate"] = _round(float((pnl > 0).mean())) if len(pnl.dropna()) else None
    losses = -pnl[pnl < 0].sum()
    summary["profit_factor"] = _round(float(pnl[pnl > 0].sum() / losses)) if losses > 0 else None
    if {"entry_price", "exit_price"} <= set(trades):
        entry = pd.to_numeric(trades["entry_price"], errors="coerce")
        exit_ = pd.to_numeric(trades["exit_price"], errors="coerce")
        change = (exit_ / entry - 1).where(~short, 1 - exit_ / entry)
        summary["avg_trade"] = _round(float(change.replace([np.inf, -np.inf], np.nan).mean()))
        quantity = next((name for name in ("shares", "quantity", "qty") if name in trades), None)
        if quantity and len(pnl.dropna()):  # pnl is after costs, so this is the average trade after costs
            size = trades["entry_value"] if "entry_value" in trades else (entry * pd.to_numeric(trades[quantity], errors="coerce").abs()
                    * (pd.to_numeric(trades["point_value"], errors="coerce") if "point_value" in trades else 1.0)
                    * (pd.to_numeric(trades["entry_rate"], errors="coerce") if "entry_rate" in trades else 1.0))
            net = (pnl / size).replace([np.inf, -np.inf], np.nan).dropna()
            if len(net):
                summary["avg_trade_net"] = _round(float(net.mean()))
    if {"entry_time", "exit_time"} <= set(trades):
        held = (trades["exit_time"] - trades["entry_time"]).dt.total_seconds() / 86400
        summary["avg_hold_days"] = _round(float(held.mean()))
    symbols = trades["symbol"].astype(str) if "symbol" in trades else pd.Series(dtype=str)
    summary["symbols"] = int(symbols.nunique())
    counts = symbols.value_counts().head(LIMITS["top"])
    summary["top"] = [] if hide_symbols else [[_cap(str(name), LIMITS["label"]), int(n)] for name, n in counts.items()]
    return summary


def _hider(trades: pd.DataFrame | None):
    """Replace every traded symbol in a text: anywhere for three letters or more, as a whole word for shorter ones."""
    symbols = sorted({str(s) for s in trades["symbol"].dropna()} if trades is not None and "symbol" in trades
                     else set(), key=len, reverse=True)
    parts = [re.escape(s) if len(s) >= 3 else rf"\b{re.escape(s)}\b" for s in symbols if s.strip()]
    pattern = re.compile("|".join(parts), re.IGNORECASE) if parts else None
    return (lambda text: pattern.sub(HIDDEN, str(text))) if pattern else (lambda text: str(text))


def _bar_size(index: pd.DatetimeIndex) -> str:
    step = pd.Series(index).diff().median()
    if pd.isna(step) or step >= pd.Timedelta(hours=20):
        return "daily" if pd.isna(step) or step < pd.Timedelta(days=5) else "weekly" if step < pd.Timedelta(
            days=20) else "monthly"
    minutes = int(step.total_seconds() // 60)
    return "hourly" if minutes == 60 else f"{minutes}-minute"


def _day(stamp: pd.Timestamp) -> str:
    stamp = pd.Timestamp(stamp)
    return f"{stamp:%Y-%m-%d}" if stamp == stamp.normalize() else f"{stamp:%Y-%m-%d %H:%M}"


def _number(value: Any, scale: float = 1.0) -> float | None:
    try:
        number = float(value) * scale
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _count(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _round(value: Any) -> float | int | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    number = _number(value)
    return None if number is None else round(number, 6)


def _cap(text: Any, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# --- the link preview picture ---------------------------------------------------------------------------------------

CARD_SIZE = (1200, 630)


THEMES = ("paper", "dark")  # paper: the photonresearch.dev look (the default); dark: the earlier look
CARD_COLOURS = {
    "paper": {"bg": "#F6F2E9", "text": "#1C1B19", "muted": "#5F5A50", "number": "#B3361F", "rule": "#D6CDBB",
              "bench": "#B4AA95", "own": "#1C1B19", "mark": "#B3361F"},
    "dark": {"bg": "#0B0F1A", "text": "#E8EDF5", "muted": "#8A94A8", "number": "#FFD166", "rule": "#222B42",
             "bench": "#8A94A8", "own": "#FFD166", "mark": "#FFD166"},
}


def render_card(payload: Mapping[str, Any]) -> bytes:
    """The picture chat apps and X show for the link: the equity curve as growth of 100 (the benchmark in grey), the
    title and key numbers, in the page's look (the site's paper look, or dark). A 1200x630 PNG, drawn here so the
    service stays cheap."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    scale = 2  # drawn at twice the size, then shrunk: smooth lines and letters
    width, height = CARD_SIZE[0] * scale, CARD_SIZE[1] * scale
    c = CARD_COLOURS[payload.get("theme", "paper")]
    image = Image.new("RGB", (width, height), c["bg"])
    draw = ImageDraw.Draw(image)

    def font(size: int):
        return ImageFont.load_default(size=size * scale)

    def text(xy, value, size, fill, bold=False, anchor="la"):
        draw.text((xy[0] * scale, xy[1] * scale), value, font=font(size), fill=fill, anchor=anchor,
                  stroke_width=scale if bold else 0, stroke_fill=fill)

    def fit(value: str, size: int, room: int) -> str:
        face = font(size)
        while value and face.getlength(value) > room * scale:
            value = value[:-2] + "…"
        return value

    m, period = payload["metrics"], payload["period"]
    pct = lambda v: "n/a" if v is None else f"{v * 100:.1f}%"  # noqa: E731
    text((60, 44), fit(payload["title"], 46, 1080), 46, c["text"], bold=True)
    text((60, 108), f"Backtest · {period['first'][:4]}-{period['last'][:4]} · {period['bars']} bars · user-submitted",
         22, c["muted"])
    numbers = [(pct(m.get("annual_return")), "a year"),
               ("n/a" if m.get("sharpe") is None else f"{m['sharpe']:.2f}", "Sharpe ratio"),
               (pct(m.get("max_drawdown")), "worst drop"),
               (f"{payload['equity']['v'][-1]:,.0f}", "100 became")]
    for i, (value, label) in enumerate(numbers):
        text((60 + i * 270, 150), value, 44, c["number"], bold=True)
        text((60 + i * 270, 204), label, 20, c["muted"])

    left, right, top, bottom = 60, 1140, 262, 560
    benchmark = payload.get("benchmark")
    curves = [benchmark["v"]] if benchmark else []
    values = [v for curve in curves + [payload["equity"]["v"]] for v in curve]
    log = max(values) / min(values) > 5
    f = math.log if log else (lambda v: v)
    low, high = f(min(values)), f(max(values))
    high = high if high > low else low + 1
    times = [pd.Timestamp(t).value for t in payload["equity"]["t"]]
    span = (times[-1] - times[0]) or 1

    def points(curve):
        return [((left + (t - times[0]) / span * (right - left)) * scale,
                 (bottom - (f(v) - low) / (high - low) * (bottom - top)) * scale) for t, v in zip(times, curve)]

    base = (bottom - (f(100) - low) / (high - low) * (bottom - top)) * scale
    draw.line([(left * scale, base), (right * scale, base)], fill=c["rule"], width=scale)
    if benchmark:
        draw.line(points(benchmark["v"]), fill=c["bench"], width=3 * scale, joint="curve")
    draw.line(points(payload["equity"]["v"]), fill=c["own"], width=4 * scale, joint="curve")

    legend = "growth of 100" + (", log scale" if log else "") + (f"  ·  pale line: {benchmark['name']}" if benchmark else "")
    text((60, 584), legend, 20, c["muted"])
    draw.rounded_rectangle(((1140 - 252) * scale, 580 * scale, (1140 - 236) * scale, 596 * scale), radius=3 * scale,
                           fill=c["mark"])
    text((1140, 584), "Made with PhotonTest", 22, c["text"], anchor="ra")
    out = io.BytesIO()
    small = image.resize(CARD_SIZE, Image.Resampling.LANCZOS)
    small.quantize(colors=96, dither=Image.Dither.NONE).save(out, format="PNG", optimize=True)  # about 40 KB
    return out.getvalue()


def make_card(payload: Mapping[str, Any]) -> bytes | None:
    """The link picture, or None without Pillow (the optional ``photontest[share]`` extra); the page then shows the
    generic PhotonTest picture."""
    try:
        card = render_card(payload)
    except ImportError:
        return None
    return card if len(card) <= LIMITS["card_bytes"] else None


def save_card(payload: Mapping[str, Any], card: bytes) -> Path:
    """The picture in the temporary folder, so a person can look at it before saying yes."""
    import tempfile

    path = Path(tempfile.gettempdir()) / f"photontest-share-{digest(payload)[:12]}.png"
    write_private(path, card)
    return path


def save_data(payload: Mapping[str, Any]) -> Path:
    """The exact data in the temporary folder, so a person can read every byte before saying yes."""
    import tempfile

    path = Path(tempfile.gettempdir()) / f"photontest-share-{digest(payload)[:12]}.json"
    write_private(path, json.dumps(payload, indent=2, ensure_ascii=False))
    return path


def badge_markdown(url: str) -> str:
    """The line to paste into a README or a post: the page's badge, linking to the page."""
    return f"[![PhotonTest backtest]({url}/badge.svg)]({url})"


# --- what goes out --------------------------------------------------------------------------------------------------


def digest(payload: Mapping[str, Any]) -> str:
    """A fingerprint of the exact page data: the MCP upload must name the digest its preview showed."""
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def preview_text(payload: Mapping[str, Any]) -> str:
    """The plain list a person reads before saying yes."""
    m, period = payload["metrics"], payload["period"]

    def pct(value: Any) -> str:
        return "n/a" if value is None else f"{value * 100:.1f}%"

    sent = [f"title: {payload['title']}",
            f"period {period['first']} to {period['last']} ({period['bars']} bars)",
            f"key numbers: annual return {pct(m.get('annual_return'))}, worst drop {pct(m.get('max_drawdown'))}, "
            f"Sharpe {'n/a' if m.get('sharpe') is None else format(m['sharpe'], '.2f')}, "
            f"trades {m.get('trades') if m.get('trades') is not None else 'n/a'}",
            f"the equity curve as growth of 100 ({len(payload['equity']['v'])} points), no account amounts",
            f"returns for {len(payload['years'])} calendar years, month by month"]
    if payload.get("benchmark"):
        sent.append(f"the {payload['benchmark']['name']} line, its numbers and its yearly returns for comparison, "
                    "and how closely the book moves with it")
    if payload["strategies"]:
        sent.append("strategies: " + ", ".join(row["name"] for row in payload["strategies"]))
    trades = payload.get("trades")
    if trades:
        top = ", ".join(name for name, _ in trades["top"]) or "symbol names hidden"
        sent.append(f"trade summary: {trades['count']} trades, {trades['symbols']} symbols ({top}); "
                    "not the trade list")
    if payload["settings"]:
        sent.append("settings: " + ", ".join(f"{k} {v}" for k, v in payload["settings"]))
    lines = ["Sent:", *(f"  - {line}" for line in sent)]
    script = payload.get("script")
    if script:
        lines.append(f"  - the script {script['name']} ({len(script['text'].splitlines())} lines), so others can "
                     "run it" + (f"; it reads {', '.join(script['data_files'])} (not sent)"
                                 if script["data_files"] else ""))
        if WRITES_FILES.search(script["text"]):
            lines.append("  Note: the script saves files (Save...As); others must change those lines to run it.")
    lines += [("Not sent: prices, data files, the trade list, user names in file paths. The script goes out as "
               "written, with its settings (account size included)." if script else
               "Not sent: prices, data files, the trade list, account size and amounts, user and folder names, the "
               "script (add --with-script)."),
              "Anyone with the link can see it; search engines may list it." if payload["public"]
              else "Anyone with the link can see it; we ask search engines to leave it out (--public lets them in)."]
    return "\n".join(lines)


# --- the service ----------------------------------------------------------------------------------------------------


def service_url() -> str:
    return (os.environ.get(URL_ENV) or DEFAULT_URL).rstrip("/")


def _with_card(payload: Mapping[str, Any], card: bytes | None) -> Mapping[str, Any]:
    import base64

    return {**payload, "card": base64.b64encode(card).decode("ascii")} if card else payload


def upload(payload: Mapping[str, Any], card: bytes | None = None) -> dict[str, str]:
    """Create the page (with its link picture, when given). Returns ``{"id", "url", "token"}``; the token is saved for
    ``update`` and ``delete``."""
    try:
        saved_shares()
    except ValueError as error:
        raise ShareError(f"{_store_path()} is damaged ({error}); move it aside, then share again") from None
    made = _call("POST", "/api/share", _with_card(payload, card))
    try:
        _save({"id": made["id"], "url": made["url"], "token": made["token"], "title": payload.get("title", ""),
               "service": service_url()})
    except (OSError, ValueError) as error:  # without the token nobody could delete the page: take it down again
        try:
            _call("DELETE", f"/api/share/{made['id']}", token=made["token"])
        except ShareError:
            raise ShareError(f"could not save the delete token ({error}), and the page {made['url']} is still online. "
                             f"To delete it: curl -X DELETE -H 'Authorization: Bearer {made['token']}' "
                             f"{service_url()}/api/share/{made['id']}") from None
        raise ShareError(f"could not save the page's delete token in {_store_path()} ({error}); the page was "
                         "removed again") from None
    return made


def update(share_id: str, payload: Mapping[str, Any], card: bytes | None = None) -> dict[str, str]:
    """Replace the page's data and picture (a re-share, or a paper or live book's new day); the link stays."""
    made = _call("PUT", f"/api/share/{share_id}", _with_card(payload, card), token=_token(share_id))
    entry = next(e for e in saved_shares() if e["id"] == share_id)
    _save({**entry, "title": payload.get("title", "")})
    return made


def delete(share_id: str) -> None:
    _call("DELETE", f"/api/share/{share_id}", token=_token(share_id))
    _write_store([entry for entry in saved_shares() if entry["id"] != share_id])


def fetch(share_id: str) -> dict[str, Any]:
    """The page data of any share (for ``rerun`` and for agents reading a link)."""
    return _call("GET", f"/api/share/{share_id}")


def saved_shares() -> list[dict[str, str]]:
    path = _store_path()
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def _token(share_id: str) -> str:
    for entry in saved_shares():
        if entry["id"] == share_id:
            return entry["token"]
    raise ShareError(f"no saved token for {share_id} on this computer (photontest share list shows the saved ones)")


def _store_path() -> Path:
    if os.environ.get(STORE_ENV):
        return Path(os.environ[STORE_ENV]).expanduser()
    import platformdirs

    return Path(platformdirs.user_config_dir(appname="photontest", appauthor=False)) / "shares.json"


def _save(entry: dict[str, str]) -> None:
    _write_store([*(e for e in saved_shares() if e["id"] != entry["id"]), entry])


def _write_store(entries: list[dict[str, str]]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    import tempfile

    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".shares-", suffix=".tmp")  # mode 0600
    with os.fdopen(handle, "w", encoding="utf-8") as stream:
        json.dump(entries, stream, indent=2)
    os.replace(temporary, path)


def _call(method: str, route: str, body: Mapping[str, Any] | None = None, *, token: str | None = None) -> Any:
    from photontest import __version__

    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    headers = {"User-Agent": f"photontest/{__version__}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(service_url() + route, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        try:
            reason = json.loads(error.read().decode("utf-8")).get("error")
        except (ValueError, AttributeError):
            reason = None
        raise ShareError(f"the share service said {error.code}: {reason or error.reason}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ShareError(f"could not reach the share service at {service_url()}: "
                         f"{getattr(error, 'reason', error)}") from None
    return json.loads(text) if text else None
