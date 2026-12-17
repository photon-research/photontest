"""The quickstart report: one standalone dark HTML page with inline SVG charts (no extra packages)."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

BOOK_COLOR = "#7aa2f7"
SPY_COLOR = "#e0af68"
EW_COLOR = "#8b949e"
NAMES = {"book": "Book", "spy": "SPY", "equal_weight": "Equal weight"}

_CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #0f1115; color: #e6e8eb; font: 15px/1.55 -apple-system, BlinkMacSystemFont,
       "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 48px; }
h1 { font-size: 1.75rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 34px 0 12px; color: #c0caf5; }
p { margin: 8px 0; }
a { color: #7dcfff; }
code { background: #1c2230; padding: 1px 5px; border-radius: 4px; font-size: .92em; }
.muted { color: #9aa3ad; }
.small { font-size: .85rem; }
.banner { background: #3b1219; border: 1px solid #f7768e; color: #ffd7dd; padding: 12px 16px; border-radius: 8px;
          margin: 16px 0; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0; }
.tile { background: #161a22; border: 1px solid #232a36; border-radius: 10px; padding: 14px 16px; }
.tile .label { color: #9aa3ad; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }
.tile .value { font-size: 1.6rem; font-weight: 650; margin-top: 2px; }
.tile .vs { color: #9aa3ad; font-size: .9rem; }
.card { background: #161a22; border: 1px solid #232a36; border-radius: 10px; padding: 14px 16px; }
.legend span { display: inline-block; margin-right: 18px; }
.swatch { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 6px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 10px; border-bottom: 1px solid #232a36; text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: #9aa3ad; font-weight: 600; font-size: .85rem; }
.pos { color: #9ece6a; } .neg { color: #f7768e; }
.scroll { overflow-x: auto; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
ul { margin: 6px 0; padding-left: 20px; } li { margin: 4px 0; }
svg text { fill: #9aa3ad; font-size: 12px; }
.chart { overflow-x: auto; } .chart svg { min-width: 640px; display: block; }
footer { margin-top: 40px; color: #7a828c; font-size: .85rem; border-top: 1px solid #232a36; padding-top: 14px; }
"""


def _pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.{digits}f}%" if signed else f"{value * 100:.{digits}f}%"


def _cls(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) or value == 0 else ("pos" if value > 0 else "neg")


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _line_chart(series: Sequence[tuple[str, pd.Series, str]], *, log: bool, height: int, percent: bool = False,
                area: str | None = None, watermark: str | None = None, multiple: bool = False) -> str:
    """An SVG line chart of aligned daily series. ``area`` names a series drawn as a filled area."""
    width, left, right, top, bottom = 960, 64, 16, 12, 28
    index = series[0][1].index
    values = [s.to_numpy(dtype=float) for _, s, _ in series]
    flat = [v for arr in values for v in arr if math.isfinite(v)]
    transform = (lambda v: math.log10(v)) if log else (lambda v: v)
    lo, hi = transform(min(flat)), transform(max(flat))
    if percent:
        hi = 0.0
    if multiple:
        lo, hi = 0.0, max(hi, 1.0) * 1.05
    if hi - lo < 1e-9:
        hi = lo + 1.0
    plot_w, plot_h = width - left - right, height - top - bottom
    n = len(index)

    def x(i: int) -> float:
        return left + plot_w * i / max(n - 1, 1)

    def y(v: float) -> float:
        return top + plot_h * (1 - (transform(v) - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img">']
    # Horizontal grid and labels.
    if log:
        ticks = [10 ** k * m for k in range(int(math.floor(lo)), int(math.ceil(hi)) + 1) for m in (1, 2, 5)]
        ticks = [t for t in ticks if lo <= math.log10(t) <= hi]
        label = (lambda t: f"${t / 1e6:g}M" if t >= 1e6 else f"${t / 1e3:g}k")
    elif multiple:
        ticks = [k * 0.5 for k in range(0, int(hi / 0.5) + 1)]
        label = (lambda t: f"{t:.1f}x")
    else:
        step = 0.1 if (hi - lo) <= 0.6 else 0.2
        ticks = [-(k * step) for k in range(0, int((hi - lo) / step) + 1)]
        label = (lambda t: f"{t * 100:.0f}%" if abs(t) > 1e-12 else "0%")
    for t in ticks:
        yy = y(t)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}" stroke="#232a36"/>')
        parts.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end">{label(t)}</text>')
    # Year ticks.
    years = pd.DatetimeIndex(index).year
    every = 1 if len(set(years)) <= 12 else 2
    for i in range(1, n):
        if years[i] != years[i - 1] and years[i] % every == 0:
            parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{top}" y2="{top + plot_h}" stroke="#1c2230"/>')
            parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" text-anchor="middle">{years[i]}</text>')
    stride = max(1, n // 1200)
    for (name, s, color), arr in zip(series, values):
        points = " ".join(f"{x(i):.1f},{y(arr[i]):.1f}" for i in range(0, n, stride) if math.isfinite(arr[i]))
        if name == area:
            parts.append(f'<polygon points="{x(0):.1f},{y(0.0) if percent or multiple else top + plot_h:.1f} {points} '
                         f'{x(n - 1):.1f},{y(0.0) if percent or multiple else top + plot_h:.1f}" fill="{color}" '
                         f'fill-opacity="0.28" stroke="{color}" stroke-width="1.2"/>')
        else:
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
    if watermark:
        parts.append(f'<text x="{left + plot_w / 2:.0f}" y="{top + plot_h / 2:.0f}" text-anchor="middle" '
                     f'style="font-size:44px;font-weight:700;fill:#f7768e;opacity:.35">{html.escape(watermark)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _legend(items: Sequence[tuple[str, str]]) -> str:
    return '<div class="legend small">' + "".join(
        f'<span><i class="swatch" style="background:{color}"></i>{html.escape(name)}</span>' for name, color in items
    ) + "</div>"


def _windows_table(windows: Sequence[Mapping[str, Any]], names: Mapping[str, str]) -> str:
    rows = []
    for w in windows:
        for i, key in enumerate(("book", "spy", "equal_weight")):
            m = w[key]
            period = html.escape(w["label"]) if i == 0 else ""
            name = "<b>Book</b>" if key == "book" else html.escape(names[key])
            rows.append(f"<tr{' class=first' if i == 0 else ''}><td>{period}</td><td style='text-align:left'>{name}"
                        f"</td><td class='{_cls(m['annual_return'])}'>{_pct(m['annual_return'])}</td>"
                        f"<td>{m['sharpe']:.2f}</td><td>{_pct(m['max_drawdown'])}</td></tr>")
    return ("<div class='scroll'><table><tr><th>Period</th><th style='text-align:left'>Portfolio</th><th>A year</th>"
            "<th>Sharpe</th><th>Worst drop</th></tr>" + "".join(rows) + "</table></div>")


def _years_table(years: Sequence[Mapping[str, Any]], names: Mapping[str, str]) -> str:
    rows = []
    for y in years:
        diff = y["book"] - y["spy"]
        rows.append(f"<tr><td>{html.escape(str(y['label']))}</td><td class='{_cls(y['book'])}'>{_pct(y['book'])}</td>"
                    f"<td class='{_cls(y['spy'])}'>{_pct(y['spy'])}</td>"
                    f"<td class='{_cls(diff)}'>{_pct(diff, signed=True)}</td>"
                    f"<td class='{_cls(y['equal_weight'])}'>{_pct(y['equal_weight'])}</td></tr>")
    spy, ew = html.escape(names["spy"]), html.escape(names["equal_weight"])
    return (f"<div class='scroll'><table><tr><th>Year</th><th>Book</th><th>{spy}</th><th>Book minus {spy}</th>"
            f"<th>{ew}</th></tr>" + "".join(rows) + "</table></div>")


def _sensitivity_table(rows: Sequence[Mapping[str, Any]]) -> str:
    out = []
    for r in rows:
        m = r["book"]
        out.append(f"<tr><td>{html.escape(r['label'])}</td><td class='{_cls(m['annual_return'])}'>"
                   f"{_pct(m['annual_return'])}</td><td>{m['sharpe']:.2f}</td><td>{_pct(m['max_drawdown'])}</td></tr>")
    return ("<div class='scroll'><table><tr><th>Run</th><th>A year</th><th>Sharpe</th><th>Worst drop</th></tr>"
            + "".join(out) + "</table></div>")


def _holdings_table(shares: Mapping[str, float], names: Mapping[str, str]) -> str:
    rows = "".join(f"<tr><td>{html.escape(sym)}</td><td style='text-align:left'>{html.escape(names.get(sym, ''))}</td>"
                   f"<td>{_pct(share, 0)}</td></tr>" for sym, share in shares.items())
    return ("<div class='scroll'><table><tr><th>Fund</th><th style='text-align:left'>What it holds</th>"
            "<th>Months held</th></tr>"
            + rows + "</table></div>")


def write_report(path: str | Path, summary: Mapping[str, Any], series: Mapping[str, pd.Series], *,
                 rules: Sequence[str], next_steps: Sequence[str], gross: pd.Series | None = None) -> Path:
    """Write the page. ``summary`` is ``run_quickstart``'s result; ``series`` holds the daily values of the book, SPY and
    the equal-weight mix, all starting at $100,000. ``rules`` and ``next_steps`` are HTML snippets."""
    path = Path(path)
    made_up = summary["made_up"]
    names = {key: (f"{name} (made-up)" if made_up and key != "book" else name) for key, name in NAMES.items()}
    mark = "MADE-UP PRICES" if made_up else None
    b, s, ew = summary["book"], summary["spy"], summary["equal_weight"]
    data, ys = summary["data"], summary["year_summary"]
    title = summary["book_name"] + (" on made-up prices" if made_up else "")
    banner = ("<div class='banner'>MADE-UP PRICES. This run used generated prices, not market data. The numbers "
              "below say nothing about how this book would have done. Run <code>photontest quickstart</code> with an "
              "internet connection for real prices.</div>") if made_up else ""
    colors = {"book": BOOK_COLOR, "spy": SPY_COLOR, "equal_weight": EW_COLOR}
    order = ("equal_weight", "spy", "book")  # the book is drawn last, on top
    equity_svg = _line_chart([(names[k], series[k], colors[k]) for k in order], log=True, height=340, watermark=mark)
    drawdowns = {k: v / v.cummax() - 1 for k, v in series.items()}
    drawdown_svg = _line_chart([(names[k], drawdowns[k], colors[k]) for k in ("spy", "book")],
                               log=False, height=190, percent=True, area="Book", watermark=mark)
    lev = summary["leverage"]
    gross_svg = "" if gross is None or not len(gross) else _line_chart(
        [("Gross", gross.fillna(0.0), BOOK_COLOR)], log=False, height=170, multiple=True, area="Gross", watermark=mark)
    legend = _legend([(f"{summary['book_name']} (the book)", BOOK_COLOR), (f"{names['spy']}, bought and held", SPY_COLOR),
                      (f"The same eight funds in equal parts, rebalanced monthly{' (made-up)' if made_up else ''}",
                       EW_COLOR)])
    behind = "" if made_up else (
        f"It trailed SPY in {ys['behind_spy']} of {ys['full_years']} full years"
        + (f" and held up better in the years SPY fell ({', '.join(map(str, ys['ahead_in_spy_down_years']))})."
           if ys["ahead_in_spy_down_years"] else "."))
    one_line = ("Six textbook rules in one account: a monthly rotation across eight stock, bond, gold and commodity "
                "funds, an SPY or TLT switch, a bond and gold trend, and three short trades: a QQQ dip, a weak-close "
                "rule on SPY and QQQ, and TLT over each month's last five sessions.")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}: PhotonTest quickstart report</title><style>{_CSS}</style></head>
<body><main>
<div class="muted small">PhotonTest quickstart report · {'MADE-UP PRICES, not market data' if made_up else 'past results, not a recommendation'}</div>
<h1>{html.escape(title)}</h1>
<p>{one_line}</p>
<p class="muted small">Test {html.escape(summary['period']['first'])} to {html.escape(summary['period']['last'])} ·
{'made-up daily prices, made' if made_up else html.escape(data['source']) + ' daily prices, saved'} {html.escape(data['saved_at'])} · $100,000 start · costs included ·
PhotonTest {html.escape(summary['photontest_version'])}, {html.escape(summary['core_path'])} core,
{summary['seconds']:.1f} s</p>
{banner}
<div class="tiles">
  <div class="tile"><div class="label">Annual return</div><div class="value">{_pct(b['annual_return'])}</div>
    <div class="vs">{html.escape(names['spy'])} {_pct(s['annual_return'])} · equal weight {_pct(ew['annual_return'])}</div></div>
  <div class="tile"><div class="label">Worst drop</div><div class="value">{_pct(b['max_drawdown'])}</div>
    <div class="vs">{html.escape(names['spy'])} {_pct(s['max_drawdown'])} · equal weight {_pct(ew['max_drawdown'])}</div></div>
  <div class="tile"><div class="label">Sharpe ratio</div><div class="value">{b['sharpe']:.2f}</div>
    <div class="vs">{html.escape(names['spy'])} {s['sharpe']:.2f} · equal weight {ew['sharpe']:.2f}</div></div>
  <div class="tile"><div class="label">$100,000 became</div><div class="value">{_money(b['final_value'])}</div>
    <div class="vs">{html.escape(names['spy'])} {_money(s['final_value'])}</div></div>
</div>
<p class="muted small">{behind}</p>
<p class="muted small"><b>How much it holds.</b> {lev['gross_mean']:.2f} times the account on average and
{lev['gross_max']:.2f} times at most. Above 1.0 it borrows, at 5% a year; it was above 1.0 on
{lev['days_borrowing']:.0%} of days and paid {lev['interest_per_year']:.2%} of the account a year in interest.</p>

<h2>Account value</h2>
<div class="card">{legend}<div class="chart">{equity_svg}</div>
<p class="muted small">Log scale: equal steps are equal percentage changes. All three start at the close before the
book's first trade. SPY and the equal-weight mix reinvest dividends and pay no costs.</p></div>

<h2>How much it holds</h2>
<div class="card">{_legend([('Holdings as a multiple of the account (1.0x = fully invested, above it = borrowed)', BOOK_COLOR)])}<div class="chart">{gross_svg}</div></div>

<h2>Drops from the last high</h2>
<div class="card">{_legend([('Book', BOOK_COLOR), (names['spy'], SPY_COLOR)])}<div class="chart">{drawdown_svg}</div></div>

<h2>What this book does</h2>
<div class="card"><ul>{''.join(f'<li>{line}</li>' for line in rules)}</ul></div>

<h2>By period</h2>
<div class="card">{_windows_table(summary['windows'], names)}
<p class="muted small">From June 2008 is where PhotonTest's ETF rotation example starts. Sharpe: average daily return
over its volatility, times the square root of 252, with no risk-free rate. Worst drop: the largest fall from a
previous high, on daily closes.</p></div>

<h2>Year by year</h2>
<div class="card">{_years_table(summary['years'], names)}</div>

<div class="two">
<div><h2>How sensitive is it?</h2><div class="card">{_sensitivity_table(summary['sensitivity'])}
<p class="muted small">The same rules with higher costs (3 bp a side plus $0.005 a share), with every trade one session later, and with every part 1.5 times as big.</p></div></div>
<div><h2>Where the money went</h2><div class="card">{_holdings_table(summary['months_held'], summary['fund_names'])}
<p class="muted small">{b['trades']:,} trades, about {b['trades_per_year']:.0f} a year: each month's sale and
rebuy counts.</p></div></div>
</div>

<h2>What can change these results</h2>
<div class="card"><ul>{''.join(f'<li>{html.escape(line)}</li>' for line in summary['caveats'])}</ul>
{'' if made_up else f'<p class="muted small"><b>How we picked this book.</b> {html.escape(summary["how_picked"])}</p>'}</div>

<h2>Next steps</h2>
<div class="card"><ul>{''.join(f'<li>{line}</li>' for line in next_steps)}</ul></div>

<footer>
<p><b>{'Made-up prices: these numbers describe no market.' if made_up else 'Past results, not a recommendation.'}</b>
This is a learning example of how PhotonTest works, not investment advice. A backtest is not a forecast: real
trading has costs, taxes and delays this test may not show.</p>
<p>Prices: {html.escape(data['source'])}, {html.escape(data['first'])} to {html.escape(data['last'])},
{html.escape(data['note'])}.{'' if made_up else ' PhotonTest does not supply or share them.'} File <code>{html.escape(data['path'])}</code>,
SHA-256 <code>{html.escape(data['sha256'][:16])}</code>.</p>
<p>Script <code>{html.escape(summary['script'])}</code> · your copy <code>{html.escape(summary['script_copy'])}</code>
· made {html.escape(summary['created'])}</p>
</footer>
</main></body></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    return path
