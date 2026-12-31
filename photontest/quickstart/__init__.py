"""``photontest quickstart``: download free daily ETF prices, run the Classic ETF Portfolio book, write a report.

``run_quickstart()`` is the one path the CLI, the MCP server and PhotonDesk share. It returns a JSON-ready summary.
``photontest demo`` and the MCP tool ``run_demo`` are older names for the same thing.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import re
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from photontest.quickstart.data import MADE_UP_SOURCE, SOURCE, SYMBOLS, QuickstartDataError

BOOK_NAME = "Classic ETF Portfolio"
SCRIPT = Path(__file__).with_name("classic_etf_portfolio.rts")
SCRIPT_NAME = "classic_etf_portfolio.rts"
# Short scripts to start from. They read Yahoo's prices by themselves and can trade on paper as they are. PhotonDesk's New script
# and the guides show the same files; the first line of each is its title and what it does.
READY = ("trend_200_days.rts", "buy_the_dip.rts", "etf_rotation.rts")
DATA_FILE = "data/quickstart_etfs.parquet"  # this command's own prices, beside the user's copy of the script
MADE_UP_FILE = "data/quickstart_made_up.parquet"
REPORT_FOLDER = "classic_etf_portfolio"
FUND_NAMES = {
    "SPY": "US large companies", "QQQ": "US tech-heavy Nasdaq-100", "EFA": "Developed markets outside the US",
    "EEM": "Emerging markets", "TLT": "US Treasuries, 20+ years", "IEF": "US Treasuries, 7-10 years",
    "GLD": "Gold", "DBC": "Commodities", "SHY": "US Treasuries, 1-3 years (the reserve)",
}
RANKED = ("SPY", "QQQ", "EFA", "EEM", "TLT", "IEF", "GLD", "DBC")
WINDOWS = (
    ("Full history", None, None),
    ("From June 2008", "2008-06-01", None),
    ("2018 onward", "2018-01-01", None),
)
LEVERAGES = (1, 1.5, 2)  # the values of the script's Leverage parameter
DEFAULT_LEVERAGE = 1.5
SENSITIVITY = (
    ("Costs: 3 bp a side plus $0.005 a share", {"SlipBp": 3, "PerShare": 0.005}),
    ("One session later", {"FillDelay": 1}),
)
RULES = [  # the first line, on the size of the parts, is _size_rule()
    "<b>Rotation, 40%.</b> At each month's last close it scores eight funds (US large companies SPY, US tech QQQ, "
    "developed markets EFA, emerging markets EEM, long and medium Treasuries TLT and IEF, gold GLD, commodities DBC) by "
    "the average of their 1, 3, 6 and 12 month returns and holds the three best above zero; an empty slot holds SHY, "
    "1-3 year Treasuries. It trades at the next open.",
    "<b>SPY or TLT, 10%.</b> At each month's last close it holds whichever of SPY and TLT rose more over the last 63 "
    "sessions.",
    "<b>Bond and gold trend, 15%.</b> TLT and GLD, each held while its close is above its 200-day average.",
    "<b>TLT month-end, 20%.</b> It holds TLT over the last five sessions of each month.",
    "<b>IEF month-end, 20%.</b> It holds IEF, 7-10 year Treasuries, over the last five sessions of each month.",
    "The month-end parts buy and sell at the close, which needs a market-on-close order sent just before the bell. "
    "Borrowed cash costs 5% a year. Every fill pays 1 basis point (0.01%) of slippage plus $0.0035 a share, as at a "
    "low-cost broker; the sensitivity table also shows 3 basis points plus $0.005 a share.",
    "The ideas are old and public: momentum (<a href=\"https://doi.org/10.1111/j.1540-6261.1993.tb04702.x\">Jegadeesh "
    "and Titman, 1993</a>; <a href=\"https://doi.org/10.1016/j.jfineco.2011.11.003\">Moskowitz, Ooi and Pedersen, "
    "2012</a>), trend and ETF rotation (<a href=\"https://papers.ssrn.com/sol3/papers.cfm?abstract_id=962461\">Faber, "
    "2007</a> and <a href=\"https://papers.ssrn.com/sol3/papers.cfm?abstract_id=1585517\">2010</a>; <a href="
    "\"https://www.optimalmomentum.com/global-equities-momentum/\">Antonacci, 2014</a>) and the Treasury month-end "
    "effect (<a href=\"https://quantpedia.com/\">Quantpedia</a>).",
]


def _size_rule(leverage: float) -> str:
    text = "Five textbook rules share one account. Each has a fixed share at Leverage 1; "
    if leverage == 1:
        return text + ("this run uses Leverage 1, so the parts add up to 105% at most. The script's own setting is "
                       f"Leverage {DEFAULT_LEVERAGE:g}.")
    return text + (f"the book runs at Leverage {leverage:g}, so every part is {leverage:g} times as big and the account "
                   "borrows when the parts add up to more than it holds.")


def scripts_dir() -> Path:
    """PhotonDesk's scripts folder (``PHOTONDESK_SCRIPTS_DIR`` overrides ``~/PhotonTest/scripts``)."""
    env = os.environ.get("PHOTONDESK_SCRIPTS_DIR")
    return Path(env).expanduser() if env else Path.home() / "PhotonTest" / "scripts"


def default_output(made_up: bool = False, leverage: float = DEFAULT_LEVERAGE) -> Path:
    """Real and made-up runs, and runs at another leverage, write to different folders: none replaces another."""
    size = "" if leverage == DEFAULT_LEVERAGE else f"_{leverage:g}x"
    return Path.home() / "PhotonTest" / "reports" / (REPORT_FOLDER + size + ("_made_up" if made_up else ""))


def data_path() -> Path:
    """Where the downloaded prices live, beside the user's copy of the script."""
    return scripts_dir() / DATA_FILE


def on_saved_prices(text: str) -> str:
    """The script's text on ``DATA_FILE`` in place of Yahoo's prices: what this command runs, also offline."""
    return re.sub(r"(?ms)^Import:\n.*?^Settings:\n", lambda _: f"Settings:\n    DataFile: {DATA_FILE}\n", text, count=1)


def install_user_copy(folder: Path | None = None, name: str = SCRIPT_NAME) -> Path:
    """Write the user's editable copy of a script into the scripts folder; an existing copy is never replaced."""
    copy = (folder or scripts_dir()) / name
    copy.parent.mkdir(parents=True, exist_ok=True)
    try:
        with copy.open("x", encoding="utf-8") as handle:  # "x": never replace a copy another process just wrote
            handle.write(SCRIPT.with_name(name).read_text(encoding="utf-8"))
    except FileExistsError:
        pass
    return copy


def _source_checkout() -> Path | None:
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() and (root / "rust_core").is_dir() else None


def install_hint(extra: str) -> str:
    """The pip command that adds an extra, for a source checkout or an installed package."""
    root = _source_checkout()
    return (f"python -m pip install -e \"{root}[{extra}]\"" if root else f"python -m pip install \"photontest[{extra}]\"")


def _account(results: Sequence[dict]) -> dict:
    for row in results:
        if row.get("equity_curve_role") == "account" or str(row.get("name", "")).upper() == "PORTFOLIO":
            return row
    return results[-1]


def _run(script_data: Path, overrides: dict[str, float]) -> tuple[pd.Series, list[dict], str, float, dict]:
    from photontest.realtest_execution import run_rts

    started = time.perf_counter()
    result = run_rts(SCRIPT, source_text=on_saved_prices(SCRIPT.read_text(encoding="utf-8")), file_bindings={DATA_FILE: str(script_data)},
                     engine_options={"core": "rust_only"},
                     _parameter_overrides=overrides or None, trial_log=False)
    if note := (result.trial_log or {}).get("holdout_note"):  # your own copy of this script has days set aside
        print(note, file=sys.stderr)
    seconds = time.perf_counter() - started
    account = _account(result.results)
    dates = account.get("bar_dates") or result.results[0]["bar_dates"]
    index = pd.DatetimeIndex(dates)
    equity = pd.Series(np.asarray(account["equity_curve"], dtype=float), index=index)
    exposure = {}
    if len(account.get("gross_exposure_frac") or ()) == len(index):
        exposure["gross"] = pd.Series(np.asarray(account["gross_exposure_frac"], dtype=float), index=index)
    if len(account.get("account_interest_curve") or ()) == len(index):  # cumulative interest, negative when paid
        cumulative = pd.Series(np.asarray(account["account_interest_curve"], dtype=float), index=index)
        exposure["interest"] = cumulative.diff().fillna(cumulative.iloc[0])
    return equity, list(account.get("trades") or []), str(getattr(result, "core_path", "") or ""), seconds, exposure


def _stats(values: pd.Series) -> dict[str, float]:
    values = values.dropna()
    returns = values.pct_change().dropna()
    days = (values.index[-1] - values.index[0]).days
    annual = (values.iloc[-1] / values.iloc[0]) ** (365.25 / days) - 1 if days > 0 else float("nan")
    std = returns.std()
    sharpe = float(returns.mean() / std * math.sqrt(252)) if std > 0 else float("nan")
    drawdown = float(-(values / values.cummax() - 1).min())
    return {"annual_return": float(annual), "sharpe": sharpe, "max_drawdown": drawdown,
            "final_value": float(values.iloc[-1] / values.iloc[0] * 100_000)}


def _window(series: pd.Series, start: str | None, end: str | None) -> pd.Series:
    """The account from the close before ``start`` (so the first day's return counts) through ``end``."""
    if start is not None:
        before = series.loc[:pd.Timestamp(start) - pd.Timedelta(days=1)]
        series = series.loc[before.index[-1]:] if len(before) else series
    return series.loc[:end] if end is not None else series


def _years(series: dict[str, pd.Series]) -> list[dict]:
    """Calendar-year returns of each series; a partial first or last year is labelled with its dates."""
    book = series["book"]
    rows = []
    previous = book.index[0]
    for end in book.groupby(book.index.year).tail(1).index:
        label = str(end.year)
        if previous.year == end.year and previous.month > 1:
            first = book.index[book.index.get_loc(previous) + 1]
            label += f" (from {first:%b} {first.day})"  # no %-d: Windows strftime rejects it
        partial = end == book.index[-1] and end < _last_session_of_year(end.year)
        if partial:
            label += f" (to {end:%b} {end.day})"
        row = {"label": label, "year": end.year, "full": not partial and not label.endswith(")")}
        row.update({name: float(values[end] / values[previous] - 1) for name, values in series.items()})
        rows.append(row)
        previous = end
    return rows


def _last_session_of_year(year: int) -> pd.Timestamp:
    import pandas_market_calendars as mcal

    days = mcal.get_calendar("NYSE").valid_days(f"{year}-12-15", f"{year}-12-31")
    return pd.Timestamp(days[-1]).tz_localize(None).normalize()


def _year_summary(years: list[dict]) -> dict[str, Any]:
    full = [y for y in years if y["full"]]
    down = [y for y in full if y["spy"] < 0]
    return {"full_years": len(full), "behind_spy": sum(y["book"] < y["spy"] for y in full),
            "spy_down_years": [y["year"] for y in down],
            "ahead_in_spy_down_years": [y["year"] for y in down if y["book"] > y["spy"]]}


def _equal_weight(panel: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.Series:
    """The eight ranked funds in equal parts, rebalanced at each month's last close, no costs: what holding all
    of them would have done, so the report shows what the momentum rule adds."""
    closes = panel["C"].unstack("symbol")[list(RANKED)].reindex(dates)
    returns = closes.pct_change().fillna(0.0).to_numpy()
    month_end = np.r_[dates.to_period("M")[1:] != dates.to_period("M")[:-1], True]
    value, holdings, out = 100_000.0, np.full(len(RANKED), 100_000.0 / len(RANKED)), []
    for i in range(len(dates)):
        if i:
            holdings = holdings * (1 + returns[i])
            value = float(holdings.sum())
        out.append(value)
        if month_end[i]:
            holdings = np.full(len(RANKED), value / len(RANKED))
    return pd.Series(out, index=dates)


def _holdings(trades: list[dict], dates: pd.DatetimeIndex) -> dict[str, float]:
    months = {}  # every month with a close at which the fund was held
    for trade in trades:
        entry = int(trade["entry_date"])
        for month in dates[entry:max(int(trade["exit_date"]), entry + 1)].to_period("M").unique():
            months.setdefault(month, set()).add(trade["symbol"])
    count = max(len(months), 1)
    held = {symbol: sum(symbol in names for names in months.values()) / count for symbol in SYMBOLS}
    return dict(sorted(held.items(), key=lambda item: -item[1]))


def _desk_hint() -> str:
    try:
        import fastapi  # noqa: F401  (PhotonDesk's backend)
    except ImportError:
        return f"for the desktop app run {install_hint('gui')}, then photondesk"
    return "photondesk opens the book in the desktop app"


def _next_steps(copy: Path, made_up: bool) -> list[str]:
    try:
        import fastapi  # noqa: F401  (PhotonDesk's backend)

        desk = ""
    except ImportError:
        desk = f" Install it first: <code>{install_hint('gui')}</code>."
    steps = [
        f"See it in the desktop app: run <code>photondesk</code>. A fresh PhotonDesk opens your copy of this book, "
        f"<code>{copy}</code>. Press Ctrl+Enter to run it.{desk}",
        f"{'After that, change' if made_up else 'Change'} the rules in your copy, then run it: <code>photontest -test "
        f"{html.escape(shlex.quote(str(copy)))} --core rust_only --output "
        f"~/PhotonTest/runs/my_version</code>. <code>photontest quickstart</code> always runs the original, so its "
        f"report stays comparable.",
        "Let an AI agent do it: <code>photontest quickstart --json</code> prints this run as JSON, and the MCP "
        "server (<code>photontest-mcp --profile rts</code>) has a <code>run_quickstart</code> tool.",
        "Test your own idea on your own data: <code>photontest -test strategy.rts --data ./daily_bars.parquet "
        "--output ./results</code>. The <a href=\"https://github.com/photon-research/photontest/blob/main/docs/"
        "RTS_LANGUAGE.md\">RTS language guide</a> explains every line of the script.",
    ]
    if made_up:
        steps.insert(0, "Get real prices: connect to the internet and run <code>photontest quickstart</code>.")
    return steps


HOW_PICKED = (
    "We wrote the first version's parts, their settings and the list of variants down before running any of them, "
    "and tried twelve books in all, aiming for a Sharpe ratio of about 1. That version also had two short trades "
    "filled at the close, a QQQ dip and a weak-close rule on SPY and QQQ. In December 2026 we replaced them with the "
    "IEF month-end part, picked from about eight add-ons we tried, and set the book to Leverage 1.5; this version "
    "was chosen after seeing every year shown here."
)


def _plain(text: str) -> str:
    """The text of an HTML snippet, for JSON readers."""
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def _caveats(summary: dict[str, Any]) -> list[str]:
    if summary["made_up"]:
        return ["These prices were generated at random. The book's numbers, its years and its drops say nothing "
                "about real markets or about how the book would have done.",
                "Run photontest quickstart with an internet connection for the same book on real prices."]
    ys = summary["year_summary"]
    return [
        f"Momentum can lag for years: the book trailed SPY in {ys['behind_spy']} of {ys['full_years']} full years. "
        "It held up better in the years SPY fell"
        + (f" ({', '.join(map(str, ys['ahead_in_spy_down_years']))})." if ys["ahead_in_spy_down_years"] else "."),
        "The month-end parts buy and sell at the close, which needs a market-on-close order sent just before the "
        "bell. The sensitivity table shows every trade one session later.",
        f"Borrowing makes gains and losses bigger. At Leverage {summary['leverage']['setting']:g} the account paid "
        f"{summary['leverage']['interest_per_year']:.2%} of its value a year in interest; the sensitivity table also "
        f"shows Leverage {summary['other_leverage']['leverage']:g}.",
        "Start and end dates move the numbers: compare the rows in the By period table.",
        "Yahoo Finance can revise past prices and dividend adjustments, so a run on another day or computer can "
        "differ a little.",
        "Per-share fees are charged on dividend-adjusted prices, so fees in early years are estimates. Taxes, broker "
        "margin rules and trading halts are not modelled.",
    ]


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_quickstart(*, offline: bool = False, refresh: bool = False, output: str | Path | None = None,
             folder: str | Path | None = None, leverage: float = DEFAULT_LEVERAGE) -> dict[str, Any]:
    """Get the prices, run the book (and three sensitivity runs), write the report. Returns the summary.

    ``leverage`` scales every part (the script's ``Leverage``); the report also shows the book at Leverage 1, or at
    the script's own setting when this run is at 1.

    ``folder`` holds the user's copy of the script and, in its ``data/``, the prices (default: PhotonDesk's
    scripts folder). The packaged script always runs, so the numbers stay comparable; the copy is only written
    when missing.
    """
    from photontest import __version__
    from photontest.quickstart import data as prices
    from photontest.quickstart.report import write_report

    if leverage not in LEVERAGES:
        raise ValueError(f"leverage must be one of {', '.join(map(str, LEVERAGES))}")
    size = {"Leverage": leverage}
    output = Path(output).expanduser() if output else default_output(offline, leverage)
    prices.require_parquet()
    folder = Path(folder).expanduser() if folder else scripts_dir()
    copy = install_user_copy(folder)
    ready = [install_user_copy(folder, name) for name in READY]
    if offline:
        path = folder / MADE_UP_FILE
        panel = prices.made_up_panel()
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.to_parquet(path)
        note, downloaded = "generated on this computer", False
    else:
        path = folder / DATA_FILE
        downloaded = refresh or not path.exists()
        panel = prices.download(path) if downloaded else pd.read_parquet(path)
        note = "adjusted for dividends and splits, downloaded to this computer for your own research"
        if lost := prices.lost_days_note(panel):
            note += f". {lost}"
    dates = panel.index.get_level_values("date")

    equity, trades, core_path, seconds, exposure = _run(path, size)
    if not trades:
        raise RuntimeError("the book made no trades on these prices")
    bar_dates = equity.index
    first_trade = bar_dates[min(int(t["entry_date"]) for t in trades)]
    base = bar_dates[bar_dates.get_loc(first_trade) - 1]
    book = equity.loc[base:]
    spy_close = panel["C"].xs("SPY", level="symbol").reindex(book.index)
    series = {"book": book, "spy": spy_close / spy_close.iloc[0] * 100_000,
              "equal_weight": _equal_weight(panel, book.index)}

    windows = [{"label": label, **{name: _stats(_window(values, start, end)) for name, values in series.items()}}
               for label, start, end in WINDOWS]
    sensitivity = [{"label": "As written" if leverage == DEFAULT_LEVERAGE else f"This run (Leverage {leverage:g})",
                    "book": windows[0]["book"]}]
    for label, overrides in SENSITIVITY:
        sensitivity.append({"label": label, "book": _stats(_run(path, {**size, **overrides})[0].loc[base:])})
    other = DEFAULT_LEVERAGE if leverage == 1 else 1
    note_other = " (the script's own setting)" if other == DEFAULT_LEVERAGE else " (the plain shares of the rules)"
    sensitivity.append({"label": f"Leverage {other:g}{note_other}",
                        "book": _stats(_run(path, {"Leverage": other})[0].loc[base:])})
    gross = exposure["gross"].loc[base:] if "gross" in exposure else pd.Series(dtype=float)
    interest = exposure["interest"].loc[base:] if "interest" in exposure else pd.Series(dtype=float)
    exposure_summary = {"setting": leverage, "gross_mean": float(gross.mean()) if len(gross) else float("nan"),
                        "gross_max": float(gross.max()) if len(gross) else float("nan"),
                        "days_borrowing": float((gross > 1.0005).mean()) if len(gross) else float("nan"),
                        "interest_per_year": float(-interest.sum() / book.mean() / ((book.index[-1] - book.index[0]).days
                                                                             / 365.25)) if len(interest) else 0.0}
    years = _years(series)
    years_held = (book.index[-1] - book.index[0]).days / 365.25
    summary: dict[str, Any] = {
        "status": "ok",
        "book_name": BOOK_NAME,
        "made_up": offline,
        "data": {"source": MADE_UP_SOURCE if offline else SOURCE, "path": str(path), "note": note,
                 "lost": "" if offline else prices.lost_days_note(panel),
                 "downloaded_now": downloaded, "symbols": list(SYMBOLS),
                 "saved_at": f"{datetime.fromtimestamp(path.stat().st_mtime, timezone.utc):%Y-%m-%d %H:%M} UTC",
                 "sha256": _sha256(path), "first": f"{dates.min():%Y-%m-%d}", "last": f"{dates.max():%Y-%m-%d}"},
        "period": {"first": f"{first_trade:%Y-%m-%d}", "last": f"{book.index[-1]:%Y-%m-%d}"},
        "core_path": core_path, "seconds": round(seconds, 2),
        "book": {**windows[0]["book"], "trades": len(trades), "trades_per_year": len(trades) / years_held},
        "spy": windows[0]["spy"], "equal_weight": windows[0]["equal_weight"],
        "windows": windows, "years": years, "year_summary": _year_summary(years), "sensitivity": sensitivity,
        "leverage": exposure_summary,
        "other_leverage": {"leverage": other, **sensitivity[-1]["book"]},
        "months_held": _holdings(trades, bar_dates),
        "fund_names": FUND_NAMES, "rules": [_plain(line) for line in [_size_rule(leverage), *RULES]],
        "how_picked": None if offline else HOW_PICKED,
        "next_steps": [_plain(line) for line in _next_steps(copy, offline)],
        "units": {"returns": "fractions: 0.11 is 11% (annual_return, max_drawdown, years)",
                  "months_held": "share of the book's months in which it held each fund",
                  "leverage": "setting: the script's Leverage; gross exposure as a multiple of the account; "
                              "interest_per_year as a fraction of it"},
        "script": str(SCRIPT), "script_copy": str(copy),
        "ready_scripts": {str(path): SCRIPT.with_name(path.name).read_text(encoding="utf-8").partition(":")[0].lstrip("/ ")
                          for path in ready},
        "photontest_version": __version__, "created": f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
    }
    summary["caveats"] = _caveats(summary)
    output.mkdir(parents=True, exist_ok=True)
    report = write_report(output / "report.html", summary, series, gross=gross,
                          rules=[_size_rule(leverage), *RULES], next_steps=_next_steps(copy, offline))
    pd.DataFrame({**series, "gross_exposure": gross}).rename_axis("date").to_csv(output / "equity.csv")
    table = pd.DataFrame(trades)
    for column in ("entry_date", "exit_date"):  # the engine counts bars; people read dates
        if column in table:
            table[column] = [f"{bar_dates[int(i)]:%Y-%m-%d}" for i in table[column]]
    table.to_csv(output / "trades.csv", index=False)
    summary["files"] = {"report": str(report), "equity": str(output / "equity.csv"),
                        "trades": str(output / "trades.csv"), "summary": str(output / "summary.json")}
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _terminal(summary: dict[str, Any]) -> str:
    b, s, data, ys, lev = (summary["book"], summary["spy"], summary["data"], summary["year_summary"],
                           summary["leverage"])
    other = summary["other_leverage"]
    lines = []
    if summary["made_up"]:
        lines += ["", "  MADE-UP PRICES: generated, not market data. These numbers say nothing about real markets.", ""]
    lines += [
        f"PhotonTest quickstart: {summary['book_name']} at Leverage {lev['setting']:g}",
        f"  Prices   {data['source']}, {len(data['symbols'])} ETFs, {data['first']} to {data['last']}"
        + ("" if summary["made_up"] else " (downloaded now)" if data["downloaded_now"]
           else " (saved earlier; --refresh gets newer bars)"),
        *([f"           {data['lost']}"] if data["lost"] else []),
        f"  Backtest {summary['period']['first']} to {summary['period']['last']}, {summary['core_path']} core, "
        f"{summary['seconds']:.1f} s, costs included",
        "",
        f"  {'':18}{'Book':>9}{'SPY' if not summary['made_up'] else 'fake SPY':>9}",
        f"  {'Annual return':18}{b['annual_return'] * 100:>8.1f}%{s['annual_return'] * 100:>8.1f}%",
        f"  {'Worst drop':18}{b['max_drawdown'] * 100:>8.1f}%{s['max_drawdown'] * 100:>8.1f}%",
        f"  {'Sharpe ratio':18}{b['sharpe']:>9.2f}{s['sharpe']:>9.2f}",
        f"  {'$100,000 became':18}{'$' + format(b['final_value'] / 1000, ',.0f') + 'k':>9}"
        f"{'$' + format(s['final_value'] / 1000, ',.0f') + 'k':>9}",
        f"  At Leverage {other['leverage']:g} instead of {lev['setting']:g}: {other['annual_return'] * 100:.1f}% a year, "
        f"worst drop {other['max_drawdown'] * 100:.1f}%, Sharpe {other['sharpe']:.2f}",
        "",
        f"  Holdings {lev['gross_mean']:.2f}x the account on average, {lev['gross_max']:.2f}x at most (above 1.0x it "
        f"borrows at 5% a year; interest {lev['interest_per_year']:.2%} of the account a year)",
        *([] if summary["made_up"] else [
            f"  It trailed SPY in {ys['behind_spy']} of {ys['full_years']} full years"
            + (f" and held up better when SPY fell ({', '.join(map(str, ys['ahead_in_spy_down_years']))})."
               if ys["ahead_in_spy_down_years"] else "."), ""]),
        f"  Report   {summary['files']['report']}",
        *([] if summary["made_up"] else [f"  Share    photontest share {Path(summary['files']['report']).parent}"
                                         " (shows what goes out and asks first)"]),
        f"  Script   {summary['script_copy']} (your copy: change it, then run: photontest -test {summary['script_copy']})",
        "  Next     " + _desk_hint() + "; photontest quickstart --help lists the options",
        "", "  Start your own from a short script that works (photontest -test FILE runs it):",
        *(f"    {path}  {title}" for path, title in summary["ready_scripts"].items()),
        "  Can live read your script? photontest -check FILE --live says it, and what to change.",
        *(["", "MADE-UP PRICES: not market data."] if summary["made_up"] else []),
    ]
    return "\n".join(lines)


def _has_screen() -> bool:
    """A desktop the browser can open on: Linux says so with DISPLAY or WAYLAND_DISPLAY; Windows and macOS always
    have one, except in an SSH session."""
    if sys.platform in ("win32", "darwin"):
        return not (os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"))
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def _open_in_browser(path: str) -> bool:
    """Open the report when a person is at a graphical terminal; never for agents, pipes or SSH sessions."""
    if not sys.stdout.isatty() or not _has_screen():
        return False
    import webbrowser

    try:
        return bool(webbrowser.open(Path(path).resolve().as_uri()))
    except Exception:
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="photontest quickstart",
        description="Download free daily prices for nine ETFs from Yahoo Finance (no account or key), run the Classic "
                    "ETF Portfolio book on the Rust core and write a report. Later runs reuse the saved prices.",
        epilog="Files: your copy of the script in ~/PhotonTest/scripts (PHOTONDESK_SCRIPTS_DIR changes it), the prices "
               "beside it in data/, the report in ~/PhotonTest/reports/classic_etf_portfolio. Past results, not a "
               "recommendation.",
    )
    parser.add_argument("--offline", action="store_true",
                        help="run the same book on made-up prices (no download); the results say nothing about markets")
    parser.add_argument("--refresh", action="store_true", help="download the prices again, with the newest bars")
    parser.add_argument("--leverage", type=float, choices=LEVERAGES, default=DEFAULT_LEVERAGE,
                        help=f"size of every part: 1 for the plain shares, 1.5 or 2 to borrow (default: {DEFAULT_LEVERAGE:g})")
    parser.add_argument("--output", metavar="DIR", help="folder for the report and CSV files")
    parser.add_argument("--json", action="store_true", help="print the summary as JSON (for scripts and AI agents)")
    parser.add_argument("--no-open", action="store_true", help="do not open the report in a browser")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not args.json and not args.offline and (args.refresh or not data_path().exists()):
        print("Downloading daily prices for 9 ETFs from Yahoo Finance (about 10 seconds)...", flush=True)
    try:
        summary = run_quickstart(offline=args.offline, refresh=args.refresh, output=args.output,
                                 leverage=args.leverage)
    except QuickstartDataError as exc:
        message = f"Could not get the prices: {exc}"
        if exc.retry:
            message += ("\nTry again in a few minutes. To see the same book on made-up prices now: "
                        "photontest quickstart --offline")
        print(json.dumps({"status": "error", "error": "data", "message": message}) if args.json else message,
              file=sys.stdout if args.json else sys.stderr)
        return 1
    except Exception as exc:  # the backtest itself: most often a missing Rust core
        message = (f"The backtest could not run: {type(exc).__name__}: {exc}\n"
                   "Run photontest doctor and fix what it reports, then try again.")
        print(json.dumps({"status": "error", "error": "run", "message": message}) if args.json else message,
              file=sys.stdout if args.json else sys.stderr)
        return 2
    if args.json:
        try:
            print(json.dumps(summary, indent=2), flush=True)
        except BrokenPipeError:  # `photontest quickstart --json | head`: the reader stopped early, which is fine
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    print(_terminal(summary))
    if not args.no_open and _open_in_browser(summary["files"]["report"]):
        print("Opened the report in your browser.")
    return 0
