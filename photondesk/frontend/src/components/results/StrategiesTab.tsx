// Strategies tab of one run: the strategy drill-down (engine statistics per
// strategy, charts, year × strategy returns) plus a detail pane for the clicked
// strategy with its engine stats and its trades. Strategy correlation lives in
// the Correlation tab and the per-symbol table in the Symbols tab (G4).

import { useEffect, useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { Segmented } from "@/components/compare/WorkbenchCharts";
import { cachedPeriods } from "@/components/compare/runDataCache";
import StrategyView, { strategyCurveKey, type StrategyRow } from "@/components/strategies/StrategyView";
import TradesTab from "./TradesTab";
import { paletteFor } from "@/constants/seriesPalette";
import { strategyColor, useCompareStore } from "@/stores/compareStore";
import { useSettingsStore } from "@/stores/settingsStore";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { num2 } from "@/utils/metricFormat";
import type { RunResult } from "@/types/run";
import { labelInWindow } from "@/components/strategies/StrategyView";
import { tradeInWindow, type ResultWindow } from "@/utils/resultPeriod";
import type { RunPeriods } from "@/types/compare";

interface Props {
  run: RunResult;
  /** Opens the Trades tab filtered to a strategy (wired in ResultsPanel). */
  onSelectStrategy?: (name: string) => void;
  /** G3: the results period; the table, charts, years and the detail follow it. */
  window?: ResultWindow | null;
}

const STRATEGY_CURVE = /^Strategy: (.*) \[alloc\]$/;

export function strategyCurves(run: RunResult): Record<string, number[]> {
  const out: Record<string, number[]> = {};
  for (const [key, values] of Object.entries(run.equity_series?.curves ?? {})) {
    const m = STRATEGY_CURVE.exec(key);
    if (m) out[m[1]] = values;
  }
  return out;
}

export default function StrategiesTab({ run, onSelectStrategy, window: win }: Props) {
  // The view recomputes strategy metrics for the period's dates (whole run: saved values).
  const fixedWindow = useMemo(
    () => (win === undefined ? undefined : win && !win.full ? { start: win.start, end: win.end } : null),
    [win],
  );
  const [focus, setFocus] = useState<{ strategy: string; row: StrategyRow } | null>(null);
  const curves = useMemo(() => strategyCurves(run), [run]);
  const strategyCount = Object.keys(curves).length;
  const trades = run.trades ?? [];

  if (strategyCount === 0 && trades.length === 0) {
    return <div className="h-full flex items-center justify-center text-tiny text-slate-500">No strategy data</div>;
  }

  return (
    <StrategyView
      runs={[{ runId: run.id, sessionId: run.session_id, label: `Run #${run.run_number}`, color: "#6366f1" }]}
      scopeKey={`run:${run.id}`}
      onFocusStrategy={(strategy, row) => setFocus(strategy && row ? { strategy, row } : null)}
      onOpenStrategy={onSelectStrategy}
      fixedWindow={fixedWindow}
    >
      <>
        {focus && (
          <StrategyDetail
            key={focus.strategy}
            strategy={focus.strategy}
            row={focus.row}
            run={run}
            onOpenTrades={onSelectStrategy}
            window={win}
          />
        )}
        {strategyCount > 0 && <YearStrategyTable run={run} names={Object.keys(curves)} window={fixedWindow ?? null} />}
      </>
    </StrategyView>
  );
}

/** The clicked strategy: its engine statistics for the period, or its trades. */
function StrategyDetail({
  strategy,
  row,
  run,
  onOpenTrades,
  window: win,
}: {
  strategy: string;
  row: StrategyRow;
  run: RunResult;
  onOpenTrades?: (name: string) => void;
  window?: ResultWindow | null;
}) {
  const registry = useMetricRegistry();
  const [view, setView] = useState<"stats" | "trades">("stats");
  const strategyTrades = useMemo(
    () => (run.trades ?? []).filter((t) => (t.strategy_name || "Portfolio") === strategy && tradeInWindow(t, win ?? null)),
    [run.trades, strategy, win],
  );
  const groups = useMemo(() => {
    const known = registry.metrics.filter((m) => row.metrics[m.key] !== undefined || row.states[m.key]);
    return registry.groups
      .map((group) => ({ group, metrics: known.filter((m) => m.group === group) }))
      .filter((g) => g.metrics.length > 0);
  }, [registry, row]);

  const show = (key: string) => {
    const v = row.metrics[key];
    if (row.states[key]?.status === "positive_infinity") return "∞";
    if (typeof v !== "number" || !Number.isFinite(v)) return "—";
    return metricMeta(registry, key).format(v);
  };

  return (
    <section className="rounded border border-slate-800 bg-slate-900/40" data-testid="strategy-detail" data-strategy={strategy}>
      <header className="flex flex-wrap items-center gap-2 px-3 py-1.5 border-b border-slate-800">
        <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full" style={{ backgroundColor: row.color }} />
        <h3 className="text-tiny font-semibold text-slate-200">{strategy}</h3>
        <span className="text-mini text-slate-500">
          {row.period} · {row.source === "engine" ? "engine values saved with the run" : "engine metrics recomputed for this window"} · {strategyTrades.length} trades
        </span>
        <div className="ml-auto flex items-center gap-1.5">
          <Segmented
            ariaLabel="Strategy detail"
            options={["stats", "trades"] as const}
            value={view}
            onChange={setView}
            label={(v) => (v === "stats" ? "Stats" : "Trades")}
          />
          {onOpenTrades && (
            <button
              type="button"
              onClick={() => onOpenTrades(strategy)}
              className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini text-slate-300 hover:text-white cursor-pointer"
            >
              Open in Trades tab
            </button>
          )}
        </div>
      </header>
      {view === "stats" ? (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-x-6 gap-y-2 px-3 py-2" data-testid="strategy-detail-stats">
          {groups.map(({ group, metrics }) => (
            <div key={group}>
              <div className="text-micro uppercase tracking-widest text-slate-500 mb-0.5">{group}</div>
              <dl className="grid grid-cols-[1fr_auto] gap-x-3 text-tiny">
                {metrics.map((m) => (
                  <div key={m.key} className="contents" title={m.description}>
                    <dt className="text-slate-400">{m.label}</dt>
                    <dd className="text-right font-mono tabular-nums text-slate-200" data-metric={m.key}>{show(m.key)}</dd>
                  </div>
                ))}
              </dl>
            </div>
          ))}
        </div>
      ) : (
        <div className="h-[420px]" data-testid="strategy-detail-trades">
          <TradesTab
            trades={run.trades}
            sessionId={run.session_id}
            runId={run.id}
            equityDates={run.equity_series?.dates}
            sessionLabels={run.equity_series?.session_labels}
            strategyFilter={strategy}
            window={win}
          />
        </div>
      )}
    </section>
  );
}

interface YearRow {
  year: string;
  values: Record<string, number | null>;
}

/** Year × strategy returns (percent of each strategy's own allocated equity). */
function YearStrategyTable({ run, names, window: w }: { run: RunResult; names: string[]; window: { start: string; end: string } | null }) {
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const palette = paletteFor(colorBlindSafe);
  const strategyColors = useCompareStore((s) => s.strategyColors);
  const [data, setData] = useState<RunPeriods | null>(null);
  useEffect(() => {
    let cancelled = false;
    cachedPeriods(run.id, "Y").then((p) => { if (!cancelled) setData(p); }, () => {});
    return () => { cancelled = true; };
  }, [run.id]);

  const rows: YearRow[] = useMemo(() => {
    if (!data) return [];
    return data.periods.map((year, i) => {
      const values: Record<string, number | null> = {};
      for (const name of names) values[name] = data.curves[strategyCurveKey(name)]?.[i] ?? null;
      values.__book = data.primary ? (data.curves[data.primary]?.[i] ?? null) : null;
      return { year, values };
    }).filter((row) => !w || labelInWindow(row.year, w));
  }, [data, names, w]);

  const columns: DataColumn<YearRow>[] = useMemo(() => {
    const pct = (v: number | null) => (v === null ? "—" : `${num2(v)}%`);
    return [
      { key: "year", label: "Year", align: "left", text: (r) => r.year },
      ...names.map((name): DataColumn<YearRow> => ({
        key: name,
        label: name,
        value: (r) => r.values[name],
        polarity: "higher",
        text: (r) => pct(r.values[name]),
        render: (r) => <span>{pct(r.values[name])}</span>,
      })),
      { key: "__book", label: "Portfolio", value: (r) => r.values.__book, polarity: "higher", text: (r) => pct(r.values.__book), className: "font-semibold" },
    ];
  }, [names]);

  return (
    <section className="rounded border border-slate-800 bg-slate-900/40" data-testid="year-strategy-table">
      <header className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800">
        <h3 className="text-tiny font-semibold text-slate-200">Year × strategy return %</h3>
        <span className="text-mini text-slate-500">each strategy on its own allocated equity · gradient per column</span>
        <span className="ml-auto flex items-center gap-2">
          {names.map((n) => (
            <span key={n} className="inline-flex items-center gap-1 text-mini text-slate-400">
              <span className="inline-block h-2 w-2 rounded-full" style={{ backgroundColor: strategyColor(strategyColors, n, palette) }} />
              {n}
            </span>
          ))}
        </span>
      </header>
      <DataTable columns={columns} rows={rows} rowKey={(r) => r.year} ariaLabel="Year by strategy returns" emptyText="Loading year returns…" />
    </section>
  );
}
