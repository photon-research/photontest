"""The report pages: one standalone HTML page with inline SVG charts (no extra packages). ``write_report`` is the
quickstart's, ``write_test_report`` the one every `photontest -test --output DIR` writes, in the same style."""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

from photontest.metrics.trade_metrics import closed_by

BOOK_COLOR = "var(--book)"
SPY_COLOR = "var(--spy)"
EW_COLOR = "var(--ew)"
NAMES = {"book": "Book", "spy": "SPY", "equal_weight": "Equal weight"}

_CSS = """
:root { color-scheme: dark; --page: #0f1115; --card: #161a22; --line: #232a36; --code: #1c2230; --text: #e6e8eb;
        --muted: #9aa3ad; --head: #c0caf5; --link: #7dcfff; --pos: #9ece6a; --neg: #f7768e; --faint: #7a828c;
        --book: #7aa2f7; --spy: #e0af68; --ew: #8b949e; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--text); font: 15px/1.55 -apple-system, BlinkMacSystemFont,
       "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 48px; }
h1 { font-size: 1.75rem; margin: 0 0 4px; }
h2 { font-size: 1.15rem; margin: 34px 0 12px; color: var(--head); }
p { margin: 8px 0; }
a { color: var(--link); }
code { background: var(--code); padding: 1px 5px; border-radius: 4px; font-size: .92em; }
.muted { color: var(--muted); }
.small { font-size: .85rem; }
.banner { background: #3b1219; border: 1px solid #f7768e; color: #ffd7dd; padding: 12px 16px; border-radius: 8px;
          margin: 16px 0; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 18px 0; }
.tile { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
.tile .label { color: var(--muted); font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }
.tile .value { font-size: 1.6rem; font-weight: 650; margin-top: 2px; }
.tile .vs { color: var(--muted); font-size: .9rem; }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; }
.legend span { display: inline-block; margin-right: 18px; }
.swatch { display: inline-block; width: 12px; height: 3px; vertical-align: middle; margin-right: 6px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { padding: 7px 10px; border-bottom: 1px solid var(--line); text-align: right; white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--muted); font-weight: 600; font-size: .85rem; }
.pos { color: var(--pos); } .neg { color: var(--neg); }
.scroll { overflow-x: auto; }
.two { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
ul { margin: 6px 0; padding-left: 20px; } li { margin: 4px 0; }
svg .grid { stroke: var(--line); } svg .year { stroke: var(--code); }
svg text { fill: var(--muted); font-size: 12px; }
.chart { overflow-x: auto; } .chart svg { min-width: 640px; display: block; }
footer { margin-top: 40px; color: var(--faint); font-size: .85rem; border-top: 1px solid var(--line); padding-top: 14px; }
"""
# The paper look of photonresearch.dev. The quickstart page always has it; a test's report has it when the reader's system is light.
_PAPER_CSS = """
:root { color-scheme: light; --page: #f6f2e9; --card: #fbf8f2; --line: #d6cdbb; --code: #ece5d6; --text: #1c1b19;
        --muted: #5f5a50; --head: #1c1b19; --link: #9c2c19; --pos: #2f6b3a; --neg: #b3361f; --faint: #6f695d;
        --book: #1c1b19; --spy: #b3361f; --ew: #928366; }
h1, h2 { font-family: "Source Serif 4", Georgia, serif; font-weight: 600; }
.tile, .card { border-radius: 2px; }
.banner { background: #f2dcd5; border-color: #b3361f; color: #7d2415; }
"""
_LIGHT_CSS = f"@media (prefers-color-scheme: light) {{{_PAPER_CSS}}}\n"


def _pct(value: float | None, digits: int = 1, signed: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value * 100:+.{digits}f}%" if signed else f"{value * 100:.{digits}f}%"


def _cls(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) or value == 0 else ("pos" if value > 0 else "neg")


def _money(value: float) -> str:
    return f"${value:,.0f}"


def _round_step(span: float) -> float:
    """A 1, 2 or 5 step that puts about five lines on ``span``."""
    size = 10.0 ** math.floor(math.log10(span / 5))
    return next(size * m for m in (1, 2, 5, 10) if size * m >= span / 5)


def _line_chart(series: Sequence[tuple[str, pd.Series, str]], *, log: bool, height: int, percent: bool = False,
                area: str | None = None, watermark: str | None = None, multiple: bool = False,
                amount: bool = False, simulated: str | None = None, sign: str = "$") -> str:
    """An SVG line chart of aligned daily series. ``area`` names a series drawn as a filled area. ``amount``: a plain
    linear scale in the account's money. ``simulated``: the last day of simulated history, shaded up to there. ``sign``: of the money on a log
    scale."""
    width, left, right, top, bottom = 960, 64, 16, 12, 28
    index = series[0][1].index
    values = [s.to_numpy(dtype=float) for _, s, _ in series]
    flat = [v for arr in values for v in arr if math.isfinite(v)]
    transform = (lambda v: math.log10(v)) if log else (lambda v: v)
    lo, hi = transform(min(flat)), transform(max(flat))
    if percent:
        lo, hi = min(lo, -0.01), 0.0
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
    if simulated:
        shaded = x(int((pd.DatetimeIndex(index) <= pd.Timestamp(simulated)).sum()) - 1) - left
        parts.append(f'<rect x="{left}" y="{top}" width="{shaded:.1f}" height="{plot_h}" class="simulated" style="fill:var(--spy);opacity:.16"/>'
                     f'<text x="{left + 6}" y="{top + 14}">simulated history through {simulated}</text>')
    # Horizontal grid and labels.
    if log:
        ticks = [10 ** k * m for k in range(int(math.floor(lo)), int(math.ceil(hi)) + 1) for m in (1, 2, 5)]
        ticks = [t for t in ticks if lo <= math.log10(t) <= hi]
        label = (lambda t: f"{sign}{t / 1e6:g}M" if t >= 1e6 else f"{sign}{t / 1e3:g}k")
    elif multiple:
        ticks = [k * 0.5 for k in range(0, int(hi / 0.5) + 1)]
        label = (lambda t: f"{t:.1f}x")
    elif amount:
        step = _round_step(hi - lo)
        ticks = [k * step for k in range(math.ceil(lo / step), math.floor(hi / step) + 1)]
        label = (lambda t: f"{t:,.0f}" if step >= 1 else f"{t:,.2f}")
    else:
        step = _round_step(hi - lo) if hi - lo < 0.2 else 0.1 if (hi - lo) <= 0.6 else 0.2
        ticks = [-(k * step) for k in range(0, int((hi - lo) / step) + 1)]
        label = (lambda t: f"{t * 100:.3g}%" if abs(t) > 1e-12 else "0%")
    for t in ticks:
        yy = y(t)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{yy:.1f}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{left - 8}" y="{yy + 4:.1f}" text-anchor="end">{label(t)}</text>')
    # Year ticks.
    years = pd.DatetimeIndex(index).year
    every = 1 if len(set(years)) <= 12 else 2
    for i in range(1, n):
        if years[i] != years[i - 1] and years[i] % every == 0:
            parts.append(f'<line x1="{x(i):.1f}" x2="{x(i):.1f}" y1="{top}" y2="{top + plot_h}" class="year"/>')
            parts.append(f'<text x="{x(i):.1f}" y="{height - 8}" text-anchor="middle">{years[i]}</text>')
    stride = max(1, n // 1200)
    for (name, s, color), arr in zip(series, values):
        shown = range(0, n, stride)
        if percent and stride > 1:  # thinning a drawdown keeps each stretch's lowest day
            shown = [min(range(i, min(i + stride, n)), key=arr.__getitem__) for i in shown]
        points = " ".join(f"{x(i):.1f},{y(arr[i]):.1f}" for i in shown if math.isfinite(arr[i]))
        if name == area:
            parts.append(f'<polygon points="{x(0):.1f},{y(0.0) if percent or multiple else top + plot_h:.1f} {points} '
                         f'{x(n - 1):.1f},{y(0.0) if percent or multiple else top + plot_h:.1f}" fill="{color}" '
                         f'fill-opacity="0.28" stroke="{color}" stroke-width="1.2"/>')
        else:
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>')
    if watermark:
        parts.append(f'<text x="{left + plot_w / 2:.0f}" y="{top + plot_h / 2:.0f}" text-anchor="middle" '
                     f'style="font-size:44px;font-weight:700;fill:var(--neg);opacity:.35">{html.escape(watermark)}</text>')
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
    lev, other = summary["leverage"], summary["other_leverage"]
    gross_svg = "" if gross is None or not len(gross) else _line_chart(
        [("Gross", gross.fillna(0.0), BOOK_COLOR)], log=False, height=170, multiple=True, area="Gross", watermark=mark)
    legend = _legend([(f"{summary['book_name']} (the book)", BOOK_COLOR), (f"{names['spy']}, bought and held", SPY_COLOR),
                      (f"The same eight funds in equal parts, rebalanced monthly{' (made-up)' if made_up else ''}",
                       EW_COLOR)])
    behind = "" if made_up else (
        f"It trailed SPY in {ys['behind_spy']} of {ys['full_years']} full years"
        + (f" and held up better in the years SPY fell ({', '.join(map(str, ys['ahead_in_spy_down_years']))})."
           if ys["ahead_in_spy_down_years"] else "."))
    one_line = (f"Five textbook rules in one account at Leverage {lev['setting']:g}: a monthly rotation across eight stock, bond, "
                "gold and commodity funds, an SPY or TLT switch, a bond and gold trend, and TLT and IEF over each "
                "month's last five sessions.")
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}: PhotonTest quickstart report</title><style>{_CSS}{_PAPER_CSS}</style></head>
<body><main>
<div class="muted small">PhotonTest quickstart report{' · MADE-UP PRICES, not market data' if made_up else ''}</div>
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
<p><b>At Leverage {other['leverage']:g} instead of {lev['setting']:g}:</b> {_pct(other['annual_return'])} a year, worst drop
{_pct(other['max_drawdown'])}, Sharpe {other['sharpe']:.2f}. <code>photontest quickstart --leverage {other['leverage']:g}</code> writes that report.</p>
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
<p class="muted small">The same rules with higher costs (3 bp a side plus $0.005 a share), with every trade one session later, and at Leverage {other['leverage']:g}.</p></div></div>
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
{'<p><b>Made-up prices: these numbers describe no market.</b></p>' if made_up else ''}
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


def _table(heads: Sequence[str], rows: Sequence[Sequence[tuple[str, str] | str]], text: int = 1) -> str:
    """A table of cells, each a text or (text, class). The first ``text`` columns are left-aligned."""
    def line(cells: Sequence[tuple[str, str] | str], tag: str) -> str:
        out = []
        for i, cell in enumerate(cells):
            value, cls = cell if isinstance(cell, tuple) else (cell, "")
            style = " style='text-align:left'" if i < text else ""
            out.append(f"<{tag} class='{cls}'{style}>{html.escape(value)}</{tag}>")
        return f"<tr>{''.join(out)}</tr>"

    return f"<div class='scroll'><table>{line(heads, 'th')}{''.join(line(row, 'td') for row in rows)}</table></div>"


def _number(value: float | None, pattern: str, unit: str = "") -> str:
    return "n/a" if value is None else format(value, pattern) + unit


def _after_tax(taxed: Mapping[str, Any], simulated: bool) -> str:
    """The numbers after tax and the table of its years."""
    short, long = taxed["rates"]
    rates = f"{short:g}% on all gains" if short == long else (
        f"{short:g}% on gains held up to one year and on short sales, {long:g}% on longer ones")
    tiles = [("Annual return after tax", _number(taxed["annual_return_pct"], ".2f", "%")),
             ("Worst drop after tax", _number(taxed["max_drawdown_pct"], ".2f", "%")),
             ("Tax paid", f"{taxed['tax_paid']:,.0f}"), ("Tax still due if all were sold", f"{taxed['tax_if_sold']:,.0f}")]
    rows = [[str(row["year"]), *((f"{row[key]:,.0f}", _cls(row[key])) for key in ("gain_short", "gain_long")),
             f"{row['carried_loss']:,.0f}", f"{row['tax']:,.0f}"] for row in taxed["years"]]
    return (f"""<div class="tiles">{''.join(f'<div class="tile"><div class="label">{name}</div><div class="value">{value}</div></div>' for name, value in tiles)}</div>
<div class="card">{_table(["Year", "Gain up to 1 year", "Gain over 1 year", "Loss carried on", "Tax"], rows)}
<p class="muted small">{rates}. The tax of a year is taken on its last trading day; the real payment is later. Interest counts
as a gain up to 1 year. Dividends count as part of a trade's gain.{' These numbers are of the whole test, simulated days included.' if simulated else ''}</p></div>""")


def _trade_rows(trades: pd.DataFrame) -> list[list[tuple[str, str] | str]]:
    def day(value: Any) -> str:
        stamp = pd.Timestamp(value)
        return "" if pd.isna(stamp) else stamp.strftime("%Y-%m-%d" if stamp == stamp.normalize() else "%Y-%m-%d %H:%M")

    return [[str(t.strategy), f"{t.symbol} (simulated)" if getattr(t, "simulated", False) else str(t.symbol), str(t.side), day(t.entry_time), day(t.exit_time), f"{t.entry_price:,.6g}",
             f"{t.exit_price:,.6g}", f"{t.quantity:,.6g}", (f"{t.pnl:,.2f}", _cls(t.pnl)),
             f"{t.commission + t.slippage_cost:,.2f}", "" if pd.isna(t.exit_reason) else closed_by(t.exit_reason)]
            for t in trades.itertuples()]


def write_test_report(path: str | Path, *report: Any, **page: Any) -> Path:
    """Write ``report_page`` to ``path``."""
    path = Path(path)
    path.write_text(report_page(*report, **page), encoding="utf-8")
    return path


def report_page(report: Mapping[str, Any], curve: pd.DataFrame | None, trades: pd.DataFrame, *,
                title: str, script: str, core: str | None, data: str, held: pd.Series | None = None) -> str:
    """The page of a Test. ``report`` is ``cli_results.build_report``'s, so the page shows the numbers `-test`
    prints; ``curve`` is the book's equity and drawdown % by day, ``trades`` the table of trades.csv, ``held`` the
    closes of the symbol to compare with, named by it."""
    from photontest import __version__
    from photontest.cli_results import shown_name

    book, period = report.get("book") or {}, report.get("period") or {}
    of_book, taxed = book.get("percentages", ""), report.get("after_tax")
    simulated = report.get("simulated") or {}
    until, real = simulated.get("until"), simulated.get("real") or {}

    def since(name: str, pattern: str, unit: str = "") -> str:
        """The same number on real prices alone, for the line under it."""
        return f"<div class='vs'>{_number(real[name], pattern, unit)} on real prices, from {real['first_day']}</div>" if real else ""

    charts = "<div class='card muted'>This run has no account curve.</div>"
    if curve is not None:
        equity = curve["equity"]
        lines = [("Account", equity, BOOK_COLOR)]
        closes = None if held is None else held.reindex(equity.index).ffill()
        if closes is not None and closes.iloc[:1].notna().all():  # bought with the account's money at its first close
            lines.append((f"{held.name}, bought and held", closes / closes.iloc[0] * equity.iloc[0], SPY_COLOR))
        if taxed:
            index = equity.index
            values = pd.Series(taxed["equity"], index=pd.DatetimeIndex(taxed["dates"]))
            lines.insert(0, ("After tax", values.reindex(index.tz_localize(None).normalize()).set_axis(index), EW_COLOR))
        log = min([equity.min(), *(taxed["equity"] if taxed else [])]) > 0 and equity.max() / equity.min() > 5
        charts = f"""<div class="card"><div class="chart">{_line_chart(lines, log=log, height=320, amount=not log, simulated=until, sign="" if report.get("currency") else "$")}</div>{
                 _legend([(name, color) for name, _, color in lines]) if len(lines) > 1 else ''}{'<p class="muted small">Log scale: equal steps are equal percentage changes.</p>' if log else ''}</div>
<h2>Drops from the last high</h2>
<div class="card"><div class="chart">{_line_chart([("Account", curve["drawdown_pct"] / 100, BOOK_COLOR)], log=False,
                 height=190, percent=True, area="Account", simulated=until)}</div></div>"""
    signed = (lambda value: (_number(value, ".1f"), _cls(value)))
    months = {(row["year"], row["month"]): row["return_pct"] for row in report.get("months") or []}
    years = [[str(row["year"]), *(signed(months[row["year"], m]) if (row["year"], m) in months else "" for m in range(1, 13)),
              (_number(row["return_pct"], ".2f", "%"), _cls(row["return_pct"])), _number(row["max_drawdown_pct"], ".2f", "%")]
             for row in report.get("years") or []]
    month_names = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    strategies = []
    for row in report.get("strategies") or []:
        unit = f"% {row['percentages']}" if "percentages" in row else "%"
        strategies.append([shown_name(row), f"{row['trades']:,}", (_number(row["net_profit"], ",.2f"), _cls(row["net_profit"])),
                           _number(row["annual_return_pct"], ".2f", unit), _number(row["max_drawdown_pct"], ".2f", unit),
                           _number(row["sharpe"], ".3f")])
    ranked = trades.assign(pnl=pd.to_numeric(trades["pnl"], errors="coerce")).sort_values("pnl", kind="stable")
    best, worst = ranked[ranked["pnl"] > 0].iloc[::-1].head(10), ranked[ranked["pnl"] < 0].head(10)
    trade_heads = ["Strategy", "Symbol", "Side", "In", "Out", "Price in", "Price out", "Quantity", "Profit", "Costs", "Closed by"]
    first = f" (first trade {period['first_trade']})" if period.get("first_trade") else ""
    sections = [("Account value", charts),
                ("Year by year", f"<div class='card'>{_table(['Year', *month_names, 'Year', 'Worst drop'], years)}"
                 f"<p class='muted small'>Returns in percent{of_book and f' {of_book}'}. Worst drop: the deepest point of that "
                 "year below the highest value so far.</p></div>" if years else ""),
                ("After tax", _after_tax(taxed, bool(simulated)) if taxed else ""),
                ("Strategies", f"<div class='card'>{_table(['Strategy', 'Trades', 'Net profit', 'A year', 'Worst drop', 'Sharpe'], strategies)}</div>"
                 if strategies else ""),
                ("10 best trades", f"<div class='card'>{_table(trade_heads, _trade_rows(best), 3)}</div>" if len(best) else ""),
                ("10 worst trades", f"<div class='card'>{_table(trade_heads, _trade_rows(worst), 3)}</div>" if len(worst) else "")]
    shown = "<div class='card'>This run made no trade.</div>"
    if len(trades) or curve is None or curve["equity"].nunique() > 1:
        shown = f"""<div class="tiles">
  <div class="tile"><div class="label">Annual return</div><div class="value">{_number(book.get('annual_return_pct'), '.2f', '%')}</div>
    <div class="vs">{of_book and f'{of_book}, '}{book.get('annual_counts', '')}</div>{since('annual_return_pct', '.2f', '%')}</div>
  <div class="tile"><div class="label">Worst drop</div><div class="value">{_number(book.get('max_drawdown_pct'), '.2f', '%')}</div>
    <div class="vs">{of_book and f'{of_book}, '}from a previous high</div>{since('max_drawdown_pct', '.2f', '%')}</div>
  <div class="tile"><div class="label">Sharpe ratio</div><div class="value">{_number(book.get('sharpe'), '.3f')}</div>
    <div class="vs">{f"{_number(book['sharpe_above_interest'], '.3f')} above the interest rate" if "interest" in book else "no risk-free rate"}</div>{since('sharpe', '.3f')}</div>
  <div class="tile"><div class="label">Net profit</div><div class="value">{_number(book.get('net_profit'), ',.0f')}</div>
    <div class="vs">{_number(book.get('trades'), ',')} trades</div>{
        f'<div class="vs">{book["interest"]:,.0f} of it is interest on cash</div>' if "interest" in book else ''}{since('net_profit', ',.0f')}</div>
</div>
{''.join(f'<h2>{name}</h2>{body}' for name, body in sections if body)}"""
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}: PhotonTest report</title><style>{_CSS}{_LIGHT_CSS}</style></head>
<body><main>
<div class="muted small">PhotonTest report</div>
<h1>{html.escape(title)}</h1>
<p class="muted small">Test {period.get('start') or 'n/a'} to {period.get('end') or 'n/a'}{first} · PhotonTest {__version__}{core and f', {html.escape(core)} core' or ''}</p>
{''.join(f'<p class="small">{html.escape(note)}</p>' for note in [*filter(None, [report.get("currency")]), *(report.get("notes") or [])])}
{shown}
<footer>
{f"<p>Script <code>{html.escape(script)}</code>{f' · data <code>{html.escape(data)}</code>' if data else ''}</p>" if script else ''}
</footer>
</main></body></html>
"""
    return page
