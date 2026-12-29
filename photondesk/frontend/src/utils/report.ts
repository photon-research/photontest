// Single-run HTML report (Results panel "Report" / "PDF" buttons).
//
// `generateReport` is pure: it turns a run plus already-fetched data (metric
// registry, period returns, strategy rows) into one self-contained HTML file.
// `loadReportData` fetches that data; a failed fetch leaves its section with a
// short "not available" note. Every number is the engine's stored value,
// labelled and formatted by the metric registry.

import { getRunPeriods, postStats } from "@/api/compare";
import { AFTER_TAX_AMOUNTS, afterTaxNote, afterTaxNumbers } from "@/utils/afterTax";
import { downloadTextFile } from "@/utils/download";
import { lttbIndices } from "@/utils/downsample";
import { fixed, metricStatesFromReceipt, money, normalizeDisplayMetrics, pctRaw } from "@/utils/metricFormat";
import {
  DEFAULT_STRATEGY_COLUMNS,
  loadMetricRegistry,
  metricMeta,
  type MetricColumnMeta,
  type ResolvedRegistry,
  notRecorded,
} from "@/utils/metricRegistry";
import { primaryCurve } from "@/utils/normalize";
import { primaryCurveKey } from "@/utils/resultPeriod";
import { earned, falls, growth } from "@/utils/returns";
import { LEFTOVER_CASH_LABEL, percentBaseLabel, saysPercentBase } from "@/utils/strategyStats";
import type { RunPeriods, StatsRow } from "@/types/compare";
import type { AfterTax, RunResult } from "@/types/run";

export interface ReportData {
  registry: ResolvedRegistry;
  /** Yearly period returns, or null when the fetch failed. */
  yearly: RunPeriods | null;
  /** Monthly period returns, or null when the fetch failed. */
  monthly: RunPeriods | null;
  /** Rows of the strategies-scope stats call, or null when the fetch failed. */
  strategyRows: StatsRow[] | null;
  /** Generation time shown in the footer (defaults to now). */
  generatedAt?: Date;
}

type States = Record<string, { status: string; reason?: string }>;

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

export function escapeHtml(text: string): string {
  return text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function isNum(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v);
}

function stamp(iso: string | null | undefined): string {
  return iso ? iso.slice(0, 16).replace("T", " ") : "—";
}

function localStamp(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}

function formatDuration(ms: number | null): string {
  if (!isNum(ms)) return "—";
  const s = ms / 1000;
  if (s < 60) return `${s.toFixed(1)} s`;
  return `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

/** Min and max of the finite values (loop: long series overflow Math.min(...)). */
function extent(values: number[]): [number, number] {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!isNum(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return [lo, hi];
}

function compact(v: number): string {
  return v.toLocaleString("en-US", { maximumFractionDigits: Math.abs(v) >= 100 ? 0 : 2 });
}

/** Metric cell text: engine value via the registry format, "∞" or "—". */
function metricText(meta: MetricColumnMeta, value: number | null | undefined, states: States): string {
  if (isNum(value)) return escapeHtml(meta.format(value));
  return states[meta.key]?.status === "positive_infinity" ? "∞" : "—";
}

/** Green above break even, red below it: 1 for a profit factor, the starting money for the account, else zero. The share of
 *  winners and the average win have no such line. */
function signClass(meta: MetricColumnMeta, metrics: Record<string, number | null>): string {
  const value = metrics[meta.key];
  const even = meta.key === "ProfitFactor" ? 1 : meta.key === "Final Equity" ? metrics["Initial Capital"] : 0;
  if (meta.polarity !== "higher" || meta.key === "PctWins" || meta.key === "AvgWin" || !isNum(value) || !isNum(even) || value === even) return "";
  return value > even ? "pos" : "neg";
}

// ---- equity chart --------------------------------------------------------

function renderEquityChart(run: RunResult): string {
  const es = run.equity_series;
  if (!es?.dates?.length || !es.curves) return `<p class="na">No equity curve stored for this run.</p>`;
  const values = primaryCurve(es);
  const n = Math.min(values.length, es.dates.length);
  if (n < 2) return `<p class="na">No equity curve stored for this run.</p>`;
  const primaryName = primaryCurveKey(es.curves)!;
  const own = earned(es, primaryName);
  const bench = Object.entries(es.curves).find(([k]) => k.startsWith("Benchmark"));

  const W = 960;
  const H = 300;
  const DD_H = 90;
  const L = 72;
  const R = 16;
  const T = 16;
  const GAP = 34;
  const plotW = W - L - R;
  const eqH = H - T;
  const ddTop = H + GAP;
  const total = ddTop + DD_H + 24;

  const benchVals = bench ? bench[1].slice(0, n) : [];
  const [min, max] = extent(values.slice(0, n).concat(benchVals));
  const range = max - min || 1;
  const x = (i: number) => L + (i / (n - 1)) * plotW;
  const y = (v: number) => T + eqH - ((v - min) / range) * eqH;

  const path = (series: number[], ys: (v: number) => number): string => {
    const idx = lttbIndices(series.map((v) => (isNum(v) ? v : 0)), 1500);
    let d = "";
    let pen = false;
    for (const i of idx) {
      const v = series[i];
      if (!isNum(v)) { pen = false; continue; }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${ys(v).toFixed(1)}`;
      pen = true;
    }
    return d;
  };

  const dd = falls(growth(own, 0, n - 1), own.added).map((v) => v ?? NaN);
  const ddMin = Math.min(extent(dd.filter(isNum))[0], 0) || -1;
  const ddY = (v: number) => ddTop + (v / ddMin) * DD_H;
  const ddLine = path(dd, ddY);
  const ddArea = `${ddLine}L${x(n - 1).toFixed(1)},${ddTop}L${x(0).toFixed(1)},${ddTop}Z`;

  const first = escapeHtml(es.dates[0].slice(0, 10));
  const last = escapeHtml(es.dates[n - 1].slice(0, 10));
  const legend = `<div class="legend"><span><i class="sw eq"></i>${escapeHtml(primaryName)}</span>${
    bench ? `<span><i class="sw bm"></i>${escapeHtml(bench[0])}</span>` : ""
  }<span><i class="sw dd"></i>Drawdown</span></div>`;

  return `${legend}<svg class="chart" viewBox="0 0 ${W} ${total}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Portfolio equity curve and drawdown">
  <line class="grid" x1="${L}" y1="${T}" x2="${W - R}" y2="${T}"/>
  <line class="grid" x1="${L}" y1="${T + eqH}" x2="${W - R}" y2="${T + eqH}"/>
  <text class="axis" x="${L - 8}" y="${T + 4}" text-anchor="end">${escapeHtml(compact(max))}</text>
  <text class="axis" x="${L - 8}" y="${T + eqH + 4}" text-anchor="end">${escapeHtml(compact(min))}</text>
  ${bench ? `<path class="bench" data-curve="${escapeHtml(bench[0])}" d="${path(benchVals, y)}"/>` : ""}
  <path class="equity" data-curve="${escapeHtml(primaryName)}" d="${path(values.slice(0, n), y)}"/>
  <text class="axis" x="${L}" y="${H + 18}">${first}</text>
  <text class="axis" x="${W - R}" y="${H + 18}" text-anchor="end">${last}</text>
  <line class="grid" x1="${L}" y1="${ddTop}" x2="${W - R}" y2="${ddTop}"/>
  <path class="ddarea" d="${ddArea}"/>
  <path class="ddline" d="${ddLine}"/>
  <text class="axis" x="${L - 8}" y="${ddTop + 4}" text-anchor="end">0%</text>
  <text class="axis" x="${L - 8}" y="${ddTop + DD_H + 4}" text-anchor="end">${fixed(ddMin, 1)}%</text>
</svg>`;
}

// ---- stats groups --------------------------------------------------------

function renderStatsGroups(run: RunResult, registry: ResolvedRegistry, states: States): string {
  const raw = run.metrics ?? {};
  // Same display normalization as the Overview's FullStatsTable (legacy MAR rescale).
  const display = normalizeDisplayMetrics(raw);
  const present = new Set([...Object.keys(raw), ...Object.keys(states)]);
  const byGroup = new Map<string, MetricColumnMeta[]>();
  const push = (meta: MetricColumnMeta) => {
    const list = byGroup.get(meta.group) ?? [];
    list.push(meta);
    byGroup.set(meta.group, list);
  };
  for (const meta of registry.metrics) if (present.has(meta.key)) push(meta);
  for (const key of present) if (!registry.byKey.has(key)) push(metricMeta(registry, key));

  const groups = [...registry.groups, ...[...byGroup.keys()].filter((g) => !registry.groups.includes(g))];
  const cards = groups
    .filter((g) => byGroup.get(g)?.length)
    .map((group) => {
      const rows = byGroup.get(group)!
        .filter((meta) => !notRecorded(meta.key, display[meta.key]))
        .map((meta) => {
          const v = display[meta.key];
          return `<tr><td class="lbl" title="${escapeHtml(meta.description)}">${escapeHtml(meta.label)}</td><td class="val ${signClass(meta, display)}">${metricText(meta, v, states)}</td></tr>`;
        })
        .join("");
      return `<section class="card group"><h3>${escapeHtml(group)}</h3><table class="kv">${rows}</table></section>`;
    })
    .join("\n");
  return cards ? `<div class="groups">${cards}</div>` : `<p class="na">No metrics stored for this run.</p>`;
}

// ---- period tables -------------------------------------------------------

function primaryKey(p: RunPeriods): string | null {
  return p.primary && p.curves[p.primary] ? p.primary : (Object.keys(p.curves)[0] ?? null);
}

function heatCell(v: number | null | undefined, scale: number): string {
  if (!isNum(v)) return `<td class="num muted">—</td>`;
  const a = (0.12 + 0.6 * Math.min(1, Math.abs(v) / scale)).toFixed(2);
  const rgb = v > 0 ? "16,185,129" : v < 0 ? "239,68,68" : "100,116,139";
  return `<td class="num heat" style="background:rgba(${rgb},${a})">${escapeHtml(pctRaw(v))}</td>`;
}

function maxAbs(values: (number | null | undefined)[]): number {
  return Math.max(...values.filter(isNum).map(Math.abs), 1e-9);
}

function renderPeriods(yearly: RunPeriods | null, monthly: RunPeriods | null): string {
  const yKey = yearly ? primaryKey(yearly) : null;
  if (!yearly || !yKey) return `<p class="na">Period returns not available.</p>`;
  const yVals = yearly.curves[yKey];
  const yearOf = new Map(yearly.periods.map((p, i) => [p, yVals[i]]));
  const yScale = maxAbs(yVals);
  const yearlyTable = `<table class="grid-table yearly"><thead><tr><th>Year</th><th class="num">Return</th></tr></thead><tbody>${yearly.periods
    .map((p, i) => `<tr><td>${escapeHtml(p)}</td>${heatCell(yVals[i], yScale)}</tr>`)
    .join("")}</tbody></table>`;

  const mKey = monthly ? primaryKey(monthly) : null;
  let monthTable = `<p class="na">Monthly returns not available.</p>`;
  if (monthly && mKey) {
    const mVals = monthly.curves[mKey];
    const cell = new Map<string, number | null>();
    monthly.periods.forEach((p, i) => cell.set(p, mVals[i]));
    const mScale = maxAbs(mVals);
    const years = [...new Set([...yearly.periods, ...monthly.periods.map((p) => p.slice(0, 4))])].sort();
    const rows = years
      .map((year) => {
        const months = MONTHS.map((_, m) => heatCell(cell.get(`${year}-${String(m + 1).padStart(2, "0")}`), mScale)).join("");
        return `<tr><td>${escapeHtml(year)}</td>${months}${heatCell(yearOf.get(year), yScale)}</tr>`;
      })
      .join("");
    monthTable = `<table class="grid-table monthly"><thead><tr><th>Year</th>${MONTHS.map((m) => `<th class="num">${m}</th>`).join("")}<th class="num">Total</th></tr></thead><tbody>${rows}</tbody></table>`;
  }
  const curveNote = yKey ? `<p class="note">Curve: ${escapeHtml(yKey)} · non-cumulative returns in percent.</p>` : "";
  return `${curveNote}<div class="periods"><div>${yearlyTable}</div><div class="scroll">${monthTable}</div></div>`;
}

// ---- strategy table ------------------------------------------------------

function renderStrategies(rows: StatsRow[] | null, run: RunResult, registry: ResolvedRegistry): string | null {
  if (rows === null) return `<p class="na">Strategy statistics not available.</p>`;
  const mine = rows.filter((r) => r.run_id === run.id);
  const strategies = mine.filter((r) => !r.is_portfolio);
  if (strategies.length === 0) return null;
  const portfolio = mine.find((r) => r.is_portfolio);
  const metas = DEFAULT_STRATEGY_COLUMNS.map((k) => metricMeta(registry, k));
  const head = `<tr><th>Strategy</th>${metas
    .map((m) => `<th class="num" title="${escapeHtml(m.description)}">${escapeHtml(m.label)}</th>`)
    .join("")}<th class="num">Contribution %</th><th class="num">Corr to book</th></tr>`;
  const row = (r: StatsRow, name: string, bold: boolean) => {
    const metrics = r.metrics ?? {};
    const states = r.metric_states ?? {};
    const cells = metas
      .map((m) => `<td class="num ${signClass(m, metrics)}">${metricText(m, metrics[m.key], states)}</td>`)
      .join("");
    const contrib = isNum(r.contribution) ? `${fixed(r.contribution, 1)}%` : "—";
    const corr = isNum(r.corr_to_book) ? fixed(r.corr_to_book, 2) : "—";
    return `<tr${bold ? ' class="book"' : ""}><td>${escapeHtml(name)}</td>${cells}<td class="num">${contrib}</td><td class="num">${corr}</td></tr>`;
  };
  const body = [
    ...strategies.map((r) => row(r, r.strategy ?? LEFTOVER_CASH_LABEL, false)),
    ...(portfolio ? [row(portfolio, "Portfolio", true)] : []),
  ].join("");
  return `<div class="scroll"><table class="grid-table strategies"><thead>${head}</thead><tbody>${body}</tbody></table></div>${run.equity_series && saysPercentBase(run.equity_series) ? `<p class="na">${percentBaseLabel(run.equity_series)}.</p>` : ""}`;
}

// ---- page ----------------------------------------------------------------

const STYLE = `
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 28px 32px; background: #020617; color: #e2e8f0; font: 13px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-variant-numeric: tabular-nums; }
.wrap { max-width: 1120px; margin: 0 auto; }
header { border-bottom: 2px solid #6366f1; padding-bottom: 12px; margin-bottom: 20px; }
h1 { margin: 0 0 4px; font-size: 22px; font-weight: 600; }
h1 .run { color: #818cf8; font-weight: 500; }
h2 { margin: 28px 0 10px; font-size: 13px; text-transform: uppercase; letter-spacing: .08em; color: #a5b4fc; }
h3 { margin: 0; padding: 7px 12px; font-size: 11px; text-transform: uppercase; letter-spacing: .08em; color: #94a3b8; border-bottom: 1px solid #1e293b; }
.meta { color: #94a3b8; display: flex; flex-wrap: wrap; gap: 4px 18px; }
.meta b { color: #cbd5e1; font-weight: 500; }
.card { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; }
.chart-card { padding: 12px 12px 4px; }
.chart { width: 100%; height: auto; display: block; }
.chart .grid { stroke: #1e293b; stroke-width: 1; }
.chart .axis { fill: #94a3b8; font-size: 11px; }
.chart .equity { fill: none; stroke: #818cf8; stroke-width: 1.6; }
.chart .bench { fill: none; stroke: #94a3b8; stroke-width: 1.2; stroke-dasharray: 5 4; }
.chart .ddarea { fill: rgba(239,68,68,.22); stroke: none; }
.chart .ddline { fill: none; stroke: #ef4444; stroke-width: 1; }
.legend { display: flex; gap: 16px; color: #94a3b8; font-size: 11px; padding: 0 4px 6px; }
.legend .sw { display: inline-block; width: 14px; height: 0; border-top: 2px solid; vertical-align: middle; margin-right: 6px; }
.sw.eq { border-color: #818cf8; } .sw.bm { border-color: #94a3b8; border-top-style: dashed; } .sw.dd { border-color: #ef4444; }
.groups { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; align-items: start; }
table { border-collapse: collapse; width: 100%; }
.kv td { padding: 4px 12px; border-bottom: 1px solid #1e293b; }
.kv tr:last-child td { border-bottom: 0; }
.kv .lbl { color: #94a3b8; }
.kv .val { text-align: right; font-weight: 600; }
.pos { color: #34d399; } .neg { color: #f87171; }
.grid-table { background: #0f172a; border: 1px solid #1e293b; border-radius: 8px; overflow: hidden; }
.grid-table th { padding: 6px 8px; text-align: left; color: #94a3b8; font-weight: 500; font-size: 11px; background: #0b1222; border-bottom: 1px solid #1e293b; white-space: nowrap; }
.grid-table td { padding: 4px 8px; border-bottom: 1px solid #1e293b; white-space: nowrap; }
.grid-table .num { text-align: right; }
.grid-table tr.book td { font-weight: 700; border-top: 1px solid #334155; background: #111a2e; }
.heat { color: #f1f5f9; }
.muted { color: #475569; }
.periods { display: grid; grid-template-columns: 180px 1fr; gap: 12px; align-items: start; }
.scroll { overflow-x: auto; }
.monthly td, .monthly th { font-size: 11px; padding: 4px 6px; }
.na { color: #64748b; font-style: italic; margin: 6px 0; }
.note { color: #64748b; font-size: 11px; margin: -4px 0 8px; }
footer { margin-top: 36px; padding-top: 12px; border-top: 1px solid #1e293b; color: #64748b; font-size: 11px; display: flex; justify-content: space-between; }
@media (max-width: 720px) { .periods { grid-template-columns: 1fr; } body { padding: 16px; } }
@media print {
  :root { color-scheme: light; }
  @page { margin: 12mm; }
  body { background: #fff; color: #0f172a; padding: 0; font-size: 11px; }
  * { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
  .card, .grid-table { background: #fff; border-color: #cbd5e1; }
  .grid-table th { background: #f1f5f9; color: #334155; }
  .grid-table td, .kv td, h3 { border-color: #e2e8f0; }
  .grid-table tr.book td { background: #eef2ff; }
  .kv .lbl, .meta, .legend, .chart .axis { color: #475569; fill: #475569; }
  .meta b { color: #0f172a; }
  h2 { color: #4338ca; }
  .heat { color: #0f172a; }
  .pos { color: #047857; } .neg { color: #b91c1c; }
  .chart .grid { stroke: #e2e8f0; }
  .chart .equity { stroke: #4f46e5; }
  .chart .bench { stroke: #64748b; }
  section, .chart-card, tr { break-inside: avoid; }
  .scroll { overflow: visible; }
}
`;

function renderAfterTax(taxed: AfterTax, simulatedUntil?: string): string {
  const numbers = afterTaxNumbers(taxed).map(([label, value]) => `<tr><td class="lbl">${label}</td><td class="val">${value}</td></tr>`).join("");
  const rows = taxed.years.map((year) => `<tr><td>${year.year}</td>${AFTER_TAX_AMOUNTS.map(([key]) => `<td class="num">${money(year[key])}</td>`).join("")}</tr>`).join("");
  return `<h2>After tax</h2>
<section class="card group"><table class="kv">${numbers}</table></section>
<div class="scroll"><table class="grid-table"><thead><tr><th>Year</th>${AFTER_TAX_AMOUNTS.map(([, label]) => `<th class="num">${label}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>
<p class="na">${afterTaxNote(taxed, simulatedUntil)}</p>`;
}

export function generateReport(run: RunResult, sessionName: string, data: ReportData): string {
  const states: States = {
    ...metricStatesFromReceipt(run.receipt),
    ...((run as RunResult & { metric_states?: States }).metric_states ?? {}),
  };
  const dates = run.equity_series?.dates ?? [];
  const range = dates.length ? `${dates[0].slice(0, 10)} → ${dates[dates.length - 1].slice(0, 10)}` : "—";
  const title = `${sessionName} · Run #${run.run_number}${run.label ? ` · ${run.label}` : ""}`;
  const strategies = renderStrategies(data.strategyRows, run, data.registry);
  const made = run.rts?.data_used?.simulated;
  const real = made?.real;
  const generated = localStamp(data.generatedAt ?? new Date());

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${escapeHtml(title)}</title>
<style>${STYLE}</style>
</head>
<body>
<div class="wrap">
<header>
  <h1>${escapeHtml(sessionName)} <span class="run">Run #${run.run_number}${run.label ? ` · ${escapeHtml(run.label)}` : ""}</span></h1>
  <div class="meta">
    <span>Period <b>${escapeHtml(range)}</b></span>
    <span>Run date <b>${escapeHtml(stamp(run.finished_at ?? run.created_at))}</b></span>
    ${run.rts?.currency ? `<span>The account counts in <b>${escapeHtml(run.rts.currency)}</b></span>\n    ` : ""}<span>Duration <b>${escapeHtml(formatDuration(run.duration_ms))}</b></span>
  </div>
</header>${made ? `\n<p class="na">${escapeHtml(made.note)}.${real ? ` On real prices alone, from ${real.first_day}: ${real.annual_return_pct?.toFixed(2) ?? "n/a"}% a year, max drawdown ${real.max_drawdown_pct?.toFixed(2) ?? "n/a"}%, Sharpe ${real.sharpe?.toFixed(2) ?? "n/a"}` : ""}</p>` : ""}

<h2>Portfolio equity</h2>
<div class="card chart-card">${renderEquityChart(run)}</div>

<h2>Statistics</h2>
${renderStatsGroups(run, data.registry, states)}${run.rts?.after_tax ? `\n\n${renderAfterTax(run.rts.after_tax, run.rts.data_used?.simulated?.until)}` : ""}

<h2>Period returns</h2>
${renderPeriods(data.yearly, data.monthly)}

${strategies === null ? "" : `<h2>Strategies</h2>\n${strategies}`}

<footer><span>Generated by PhotonDesk</span><span>${escapeHtml(generated)}</span></footer>
</div>
</body>
</html>`;
}

/** Fetch everything the report needs, in parallel; failed parts become null. */
export async function loadReportData(run: RunResult): Promise<ReportData> {
  const [registry, yearly, monthly, strategyRows] = await Promise.all([
    loadMetricRegistry(),
    getRunPeriods(run.id, "Y").catch(() => null),
    getRunPeriods(run.id, "M").catch(() => null),
    postStats({ run_ids: [run.id], period: "full", scope: "strategies" })
      .then((res) => res.rows)
      .catch(() => null),
  ]);
  return { registry, yearly, monthly, strategyRows };
}

export function reportFileName(run: RunResult, sessionName: string): string {
  const safe = sessionName.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "") || "report";
  return `${safe}_run${run.run_number}.html`;
}

export async function printReport(run: RunResult, sessionName: string): Promise<void> {
  // Open synchronously, before any await, so popup blockers allow it.
  const win = window.open("", "_blank");
  if (!win) return;
  win.document.write(
    `<!DOCTYPE html><title>Building report…</title><body style="background:#020617;color:#94a3b8;font:14px sans-serif;padding:32px">Building report…</body>`,
  );
  const html = generateReport(run, sessionName, await loadReportData(run));
  if (win.closed) return;
  win.document.open();
  win.document.write(html);
  win.document.close();
  win.focus();
  win.print();
}

export async function downloadReport(run: RunResult, sessionName: string): Promise<void> {
  const html = generateReport(run, sessionName, await loadReportData(run));
  downloadTextFile(reportFileName(run, sessionName), html, "text/html;charset=utf-8;");
}
