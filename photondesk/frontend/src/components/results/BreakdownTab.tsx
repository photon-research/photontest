// G4 view picker on the engine's P&L breakdown (plan 4.2, W4-A data):
// Portfolio → Long / Short / StatsGroup → Strategy. The table lists every view's
// P&L and contribution in the results period with the account residual, so the
// parts visibly add up to the portfolio; the chart shows the chosen view.

import { Fragment, useEffect, useMemo, useState } from "react";
import { fixed, moneyCents } from "@/utils/metricFormat";
import { ChevronRight } from "lucide-react";
import RecordBox from "./RecordBox";
import LineChart, { type LineSeries } from "./LineChart";
import { cachedPnlAttribution } from "@/components/compare/runDataCache";
import { useThemeStore } from "@/stores/themeStore";
import { useStrategyColors } from "@/hooks/useStrategyColors";
import { useSettingsStore } from "@/stores/settingsStore";
import { colorForIndex, tokensFor } from "@/constants/tokens";
import {
  PORTFOLIO_VIEW,
  breakdownRange,
  breakdownRows,
  sameView,
  viewLabel,
  viewSeries,
  type BreakdownLevel,
  type BreakdownRow,
  type BreakdownView,
} from "@/utils/pnlBreakdown";
import { ALL_PERIOD, resolveWindow, type ResultWindow } from "@/utils/resultPeriod";
import type { RunPnlAttribution } from "@/types/compare";
import type { RunResult } from "@/types/run";

const LEVELS: { level: BreakdownLevel; label: string }[] = [
  { level: "side", label: "Side" },
  { level: "group", label: "StatsGroup" },
  { level: "strategy", label: "Strategy" },
];

// Cents: the parts add up to the portfolio to the cent.
const signedMoney = (v: number) => `${v >= 0 ? "+" : "-"}${moneyCents(Math.abs(v))}`;
const pct = (v: number | null) => (v === null ? "—" : `${v >= 0 ? "+" : ""}${fixed(v * 100, 2)}%`);
const tone = (v: number) => (v > 0 ? "text-positive" : v < 0 ? "text-negative" : "text-slate-300");

interface Props {
  run: RunResult;
  window?: ResultWindow | null;
  view: BreakdownView;
  onViewChange: (view: BreakdownView) => void;
}

export default function BreakdownTab({ run, window: windowProp, view, onViewChange }: Props) {
  const tokens = tokensFor(useThemeStore((s) => s.theme));
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const [data, setData] = useState<{ runId: string; value: RunPnlAttribution } | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    setError(null);
    cachedPnlAttribution(run.id).then(
      (value) => { if (!cancelled) setData({ runId: run.id, value }); },
      (e: unknown) => { if (!cancelled) setError(e instanceof Error ? e.message : String(e)); },
    );
    return () => { cancelled = true; };
  }, [run.id]);

  const win = useMemo(() => windowProp ?? resolveWindow(ALL_PERIOD, run.equity_series), [windowProp, run.equity_series]);
  const attribution = data?.runId === run.id ? data.value.pnl_attribution : null;
  const range = useMemo(
    () => (attribution && win ? breakdownRange(attribution, run.equity_series?.dates ?? [], win) : null),
    [attribution, win, run.equity_series],
  );
  const rows = useMemo(() => (attribution && range ? breakdownRows(attribution, range) : []), [attribution, range]);
  // A view this run does not have (a link to another run's strategy) shows the portfolio.
  const shown = attribution && viewSeries(attribution, view) ? view : PORTFOLIO_VIEW;

  const strategyColor = useStrategyColors(run.session_id, rows.filter((r) => r.view.level === "strategy").map((r) => r.view.name));

  const chart = useMemo((): LineSeries[] => {
    if (!attribution || !range) return [];
    const [i0, i1] = range;
    const x = attribution.dates.slice(i0, i1 + 1);
    const line = (v: BreakdownView, color: string): LineSeries | null => {
      const c = viewSeries(attribution, v)?.contribution;
      if (!c) return null;
      const base = i0 > 0 ? c[i0 - 1] : 0;
      return { name: viewLabel(v), fileName: v.level === "portfolio" ? "Portfolio" : undefined, x, y: c.slice(i0, i1 + 1).map((value) => (value - base) * 100), color };
    };
    const parts: BreakdownView[] = shown.level === "portfolio"
      ? [{ level: "side", name: "long" }, { level: "side", name: "short" }, { level: "residual", name: "" }]
      : [shown];
    return [
      line(PORTFOLIO_VIEW, tokens.text),
      ...parts.map((p, i) => line(p, p.level === "residual" ? tokens.benchmark : p.level === "strategy" ? strategyColor(p.name) : colorForIndex(i, colorBlindSafe))),
    ].filter((s): s is LineSeries => s !== null);
  }, [attribution, range, shown, tokens, strategyColor, colorBlindSafe]);

  if (error) return <div className="h-full flex items-center justify-center text-tiny text-red-400">Could not load the P&L breakdown: {error}</div>;
  if (!data || data.runId !== run.id) return <div className="h-full flex items-center justify-center text-tiny text-slate-500">Loading the P&L breakdown…</div>;
  if (!attribution) {
    return (
      <div className="h-full flex items-center justify-center p-6 text-center" data-testid="breakdown-off">
        <div className="flex max-w-md flex-col items-center gap-2 text-tiny text-slate-400">
          <p>This run did not record the P&L of its parts.</p>
          <RecordBox what="include_pnl_attribution" hint />
        </div>
      </div>
    );
  }

  const portfolio = rows.find((r) => r.view.level === "portfolio")!;
  const residual = rows.find((r) => r.view.level === "residual")!;
  const sum = (level: BreakdownLevel) => rows.filter((r) => r.view.level === level).reduce((s, r) => s + r.pnl, 0);
  const checks: [string, number][] = [
    ["Long + Short + residual", sum("side") + residual.pnl],
    ["Strategies + residual", sum("strategy") + residual.pnl],
  ];
  const share = (r: BreakdownRow) => (portfolio.pnl ? `${fixed((r.pnl / portfolio.pnl) * 100, 1)}%` : "—");

  const renderRow = (r: BreakdownRow, indent: boolean) => {
    const active = sameView(r.view, shown);
    const key = `${r.view.level}:${r.view.name}`;
    return (
      <tr
        key={key}
        data-view-row={key}
        aria-selected={active}
        onClick={() => onViewChange(r.view)}
        className={`border-b border-slate-800/70 cursor-pointer ${active ? "bg-indigo-900/40" : "hover:bg-slate-900/60"}`}
      >
        <td className={`px-2 py-1 whitespace-nowrap ${indent ? "pl-6 text-slate-300" : "text-slate-100 font-medium"}`}>{viewLabel(r.view)}</td>
        <td className={`px-2 py-1 text-right font-mono tabular-nums ${tone(r.pnl)}`} data-col="pnl">{signedMoney(r.pnl)}</td>
        <td className={`px-2 py-1 text-right font-mono tabular-nums ${tone(r.contribution ?? 0)}`} data-col="contribution">{pct(r.contribution)}</td>
        <td className="px-2 py-1 text-right font-mono tabular-nums text-slate-400" data-col="share">{share(r)}</td>
      </tr>
    );
  };
  const groupRows = (level: BreakdownLevel) => rows.filter((r) => r.view.level === level);

  return (
    <div className="h-full overflow-y-auto" data-testid="breakdown-tab">
      <nav aria-label="View" className="flex flex-wrap items-center gap-1.5 px-3 py-2 border-b border-slate-800" data-testid="view-picker">
        <button
          type="button"
          aria-pressed={shown.level === "portfolio"}
          onClick={() => onViewChange(PORTFOLIO_VIEW)}
          className={`rounded px-2 py-0.5 text-mini cursor-pointer ${shown.level === "portfolio" ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-300 border border-slate-700 hover:text-white"}`}
        >
          Account
        </button>
        {LEVELS.map(({ level, label }) => {
          const items = groupRows(level);
          if (items.length === 0) return null;
          return (
            <Fragment key={level}>
              <ChevronRight size={12} className="text-slate-500" aria-hidden="true" />
              <span className="text-micro uppercase tracking-wider text-slate-500">{label}</span>
              {items.map((r) => {
                const active = sameView(r.view, shown);
                return (
                  <button
                    key={r.view.name}
                    type="button"
                    aria-pressed={active}
                    data-view={`${level}:${r.view.name}`}
                    onClick={() => onViewChange(r.view)}
                    className={`rounded px-2 py-0.5 text-mini cursor-pointer ${active ? "bg-indigo-600 text-white" : "bg-slate-900 text-slate-300 border border-slate-700 hover:text-white"}`}
                  >
                    {viewLabel(r.view)}
                  </button>
                );
              })}
            </Fragment>
          );
        })}
        <span className="ml-auto"><RecordBox what="include_pnl_attribution" /></span>
      </nav>
      <LineChart
        testId="breakdown-chart"
        title={`Contribution: ${viewLabel(shown)}${shown.level === "portfolio" ? " and its parts" : ""}`}
        note="Arithmetic daily P&L / prior equity, cumulated (percent of the portfolio, not compounded)"
        filename="pnl-contribution"
        series={chart}
        ySuffix="%"
        zeroLine
        height={240}
      />
      <section className="px-3 py-2">
        <div className="text-tiny text-slate-400 font-medium mb-1">P&L in {win?.full ? "the whole run" : `${win?.start} → ${win?.end}`}</div>
        <table className="text-tiny border-collapse min-w-[520px]" aria-label="P&L breakdown">
          <thead>
            <tr className="border-b border-slate-700 text-slate-500">
              <th className="px-2 py-1 text-left font-medium">View</th>
              <th className="px-2 py-1 text-right font-medium">P&L</th>
              <th className="px-2 py-1 text-right font-medium" title="Arithmetic daily P&L / prior equity, cumulated over the period">Contribution</th>
              <th className="px-2 py-1 text-right font-medium">Share of portfolio P&L</th>
            </tr>
          </thead>
          <tbody>
            {renderRow(portfolio, false)}
            {groupRows("side").map((r) => renderRow(r, true))}
            {groupRows("group").length > 0 && (
              <tr><td colSpan={4} className="px-2 pt-2 text-micro uppercase tracking-wider text-slate-500">StatsGroups (may overlap; not a split of the account)</td></tr>
            )}
            {groupRows("group").map((r) => renderRow(r, true))}
            <tr><td colSpan={4} className="px-2 pt-2 text-micro uppercase tracking-wider text-slate-500">Strategies</td></tr>
            {groupRows("strategy").map((r) => renderRow(r, true))}
            {renderRow(residual, false)}
          </tbody>
        </table>
        <div className="mt-2 text-mini text-slate-500" data-testid="breakdown-checks">
          The account residual holds cash interest, account fees and rounding.{" "}
          {checks.map(([label, value]) => (
            <span key={label} className="mr-3 font-mono">
              {label} = {signedMoney(value)} ({Math.abs(value - portfolio.pnl) < 0.005 ? "equals the portfolio" : `differs by ${signedMoney(value - portfolio.pnl)}`})
            </span>
          ))}
        </div>
      </section>
    </div>
  );
}
