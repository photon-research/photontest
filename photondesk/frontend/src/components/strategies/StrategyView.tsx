// Strategy drill-down (Phase 2): one RealTest-style table whose rows are the
// sub-strategies of one run (the run's Strategies tab), or strategy × run rows
// across several runs (the workbench's "Strategies" rows). Numbers are the
// engine's: the full run shows the per-strategy metrics saved at run time, and
// IS / OOS / years are recomputed on the backend from the saved strategy curve.
// Each strategy keeps one colour by name in every table and chart.

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import DataTable, { tableMatrix, tableXlsxSheet, type DataColumn } from "@/components/common/DataTable";
import ColumnChooser from "@/components/compare/ColumnChooser";
import PeriodControl, { defaultSplitDate, periodWindow } from "@/components/compare/PeriodControl";
import PinButton from "@/components/compare/PinButton";
import AnalysisPanel, { ShowPanelButton, type AnalysisItem, type PeriodSeries } from "@/components/compare/AnalysisPanel";
import { Segmented, type ChartHandle } from "@/components/compare/WorkbenchCharts";
import { cachedPeriods, cachedStrategyExposure, loadAll } from "@/components/compare/runDataCache";
import StrategyEquityChart, { type BookSeries, type StrategySeries } from "./StrategyEquityChart";
import { postStats } from "@/api/compare";
import { getRunCached } from "@/stores/runCache";
import {
  getScope,
  STRATEGY_EQUITY_MODES,
  useCompareStore,
  withPinnedFirst,
  type StrategyEquityMode,
} from "@/stores/compareStore";
import { tokensFor } from "@/constants/tokens";
import { useThemeStore } from "@/stores/themeStore";
import { useStrategyColors } from "@/hooks/useStrategyColors";
import { metricColumn } from "@/utils/metricColumn";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { LEFTOVER_CASH_LABEL, percentBaseLabel, saysPercentBase } from "@/utils/strategyStats";
import { earned } from "@/utils/returns";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import { useClickOutside } from "@/hooks/useClickOutside";
import type { RunResult } from "@/types/run";
import type { RunPeriods, StatsPeriod, StatsRow, StrategyExposure } from "@/types/compare";

const BOOK = "Account";
/** The account's name in saved tables, as it always was. */
const BOOK_IN_FILES = "Portfolio";
/** A strategy's name as shown: a tracker says that it is not part of the account, as the command line does. */
const shownName = (name: string, tracker: boolean): string => (tracker ? `${name} (tracker)` : name);
const rowName = (row: StrategyRow): string =>
  row.strategy !== null ? shownName(row.strategy, row.isTracker) : row.isBook ? BOOK : LEFTOVER_CASH_LABEL;
const BOOK_COLOR = "#cbd5e1";

export const strategyCurveKey = (name: string): string => `Strategy: ${name} [alloc]`;

export interface StrategyRunRef {
  runId: string;
  sessionId: string;
  /** Short run label, e.g. "Multi-ETF Rotation #4". */
  label: string;
  /** The run's fixed colour (used when one strategy is compared across runs). */
  color: string;
}

export interface StrategyRow {
  key: string;
  runId: string;
  runLabel: string;
  strategy: string | null;
  isBook: boolean;
  isTracker: boolean;
  period: string;
  color: string;
  metrics: Record<string, number | null>;
  states: Record<string, { status: string }>;
  contribution: number | null;
  corr: number | null;
  source: string;
}

function cellValue(row: StrategyRow, key: string): number | null {
  const v = row.metrics[key];
  if (typeof v === "number" && Number.isFinite(v)) return v;
  return row.states[key]?.status === "positive_infinity" ? Infinity : null;
}


/** Map stats rows to table rows; the colour is by strategy, or by run when one strategy spans runs. */
export function toStrategyRows(
  stats: StatsRow[],
  runs: StrategyRunRef[],
  colorOf: (row: StatsRow, run: StrategyRunRef | undefined) => string,
): StrategyRow[] {
  return stats.map((row) => {
    const run = runs.find((r) => r.runId === row.run_id);
    const isBook = !!row.is_portfolio;
    return {
      key: `${row.run_id}:${isBook ? "__book" : row.strategy ?? "__cash"}:${row.period}`,
      runId: row.run_id,
      runLabel: run?.label ?? row.run_id,
      strategy: isBook ? null : (row.strategy ?? null),
      isBook,
      isTracker: !!row.is_tracker,
      period: row.period,
      color: isBook ? BOOK_COLOR : colorOf(row, run),
      metrics: row.metrics ?? {},
      states: row.metric_states ?? {},
      contribution: row.contribution ?? null,
      corr: row.corr_to_book ?? null,
      source: row.source ?? "window",
    };
  });
}

interface Props {
  runs: StrategyRunRef[];
  /** Where the IS/OOS split date is kept (compare store scope). */
  scopeKey: string;
  /** Controls shown first in the toolbar (e.g. the workbench's Rows switch). */
  toolbarLeading?: ReactNode;
  notice?: ReactNode;
  emptyHint?: string;
  /** Called with the focused strategy (or null), e.g. to show its trades. */
  onFocusStrategy?: (strategy: string | null, row: StrategyRow | null) => void;
  /** Double-click on a strategy row (e.g. open the Trades tab filtered to it). */
  onOpenStrategy?: (strategy: string) => void;
  /** Extra sections under the charts (one-run drill-down only). */
  children?: ReactNode;
  /** A date window set outside (the results period): the table, charts and
   *  details follow it and the view's own period control is hidden. Null: the whole run. */
  fixedWindow?: { start: string; end: string } | null;
}

/** Whether a period label ("2021", "2021-Q2", "2021-03") overlaps `[start, end]`. */
export function labelInWindow(label: string, w: { start: string; end: string }): boolean {
  const y = label.slice(0, 4);
  const q = /^\d{4}-Q(\d)$/.exec(label);
  const m = /^\d{4}-(\d{2})$/.exec(label);
  const first = q ? `${y}-${String(Number(q[1]) * 3 - 2).padStart(2, "0")}-01` : m ? `${label}-01` : `${y}-01-01`;
  const last = q ? `${y}-${String(Number(q[1]) * 3).padStart(2, "0")}-31` : m ? `${label}-31` : `${y}-12-31`;
  return last >= w.start && first <= w.end;
}

/** The bars of `[start, end]` (by date part) plus the bar before them (the opening value). */
function clipToWindow<T>(dates: string[], values: T[], w: { start: string; end: string }): { dates: string[]; values: T[] } {
  let i0 = 0;
  while (i0 < dates.length && dates[i0].slice(0, 10) < w.start) i0 += 1;
  let i1 = dates.length - 1;
  while (i1 >= 0 && dates[i1].slice(0, 10) > w.end) i1 -= 1;
  const from = Math.max(i0 - 1, 0);
  return i0 > i1 ? { dates: [], values: [] } : { dates: dates.slice(from, i1 + 1), values: values.slice(from, i1 + 1) };
}

export default function StrategyView({
  runs,
  scopeKey,
  toolbarLeading,
  notice,
  emptyHint,
  onFocusStrategy,
  onOpenStrategy,
  children,
  fixedWindow,
}: Props) {
  const registry = useMetricRegistry();
  const columns = useCompareStore((s) => s.strategyColumns);
  const storePeriod = useCompareStore((s) => s.period);
  const followsResults = fixedWindow !== undefined;
  const period: StatsPeriod = followsResults ? (fixedWindow ? "custom" : "full") : storePeriod;
  const periodFreq = useCompareStore((s) => s.periodFreq);
  const equityMode = useCompareStore((s) => s.strategyEquityMode);
  const sidePanel = useCompareStore((s) => s.sidePanel);
  const scopeSplit = useCompareStore((s) => getScope(s, scopeKey).splitDate);
  const customStart = useCompareStore((s) => getScope(s, scopeKey).customStart ?? null);
  const customEnd = useCompareStore((s) => getScope(s, scopeKey).customEnd ?? null);
  const pinnedMetric = useCompareStore((s) => s.pinnedMetric);
  const store = useCompareStore.getState;

  const single = runs.length === 1;
  const runKey = runs.map((r) => r.runId).join(",");

  const [results, setResults] = useState<Map<string, RunResult>>(new Map());
  const [stats, setStats] = useState<StatsRow[]>([]);
  const [saved, setSaved] = useState<Record<string, boolean>>({});
  const [statsError, setStatsError] = useState<string | null>(null);
  const [statsLoading, setStatsLoading] = useState(false);
  const [periods, setPeriods] = useState<Map<string, RunPeriods>>(new Map());
  const [exposures, setExposures] = useState<Map<string, StrategyExposure>>(new Map());
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const [hidden, setHidden] = useState<Set<string>>(new Set());
  const [strategyFilter, setStrategyFilter] = useState<string>("");
  const [copied, setCopied] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);
  useClickOutside(exportRef, () => setExportOpen(false));
  const equityChartRef = useRef<ChartHandle | null>(null);
  const sideChartRef = useRef<ChartHandle | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let cancelled = false;
    void loadAll(runs.map((ref) => getRunCached(ref.sessionId, ref.runId))).then((loaded) => {
      if (cancelled) return;
      setResults(new Map(loaded.filter((r) => r.status === "completed").map((r) => [r.id, r])));
    });
    return () => { cancelled = true; };
  }, [runKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const completedIds = useMemo(() => runs.map((r) => r.runId).filter((id) => results.has(id)), [runs, results]);
  const splitDate = scopeSplit ?? defaultSplitDate([...results.values()]);
  const win = followsResults
    ? { ready: true, split_date: null, start: fixedWindow?.start ?? null, end: fixedWindow?.end ?? null, shade: null }
    : periodWindow(period, splitDate, customStart, customEnd);
  const clip = useCallback(
    <T,>(dates: string[], values: T[]) => (fixedWindow ? clipToWindow(dates, values, fixedWindow) : { dates, values }),
    [fixedWindow?.start, fixedWindow?.end], // eslint-disable-line react-hooks/exhaustive-deps
  );

  useEffect(() => {
    if (completedIds.length === 0) {
      setStats([]);
      return;
    }
    if (!win.ready) return;
    let cancelled = false;
    setStatsLoading(true);
    postStats({
      run_ids: completedIds,
      period,
      split_date: win.split_date,
      start: win.start,
      end: win.end,
      scope: "strategies",
    })
      .then((response) => {
        if (cancelled) return;
        setStats(response.rows);
        setSaved(response.strategies_saved ?? {});
        setStatsError(null);
      })
      .catch((e: Error) => { if (!cancelled) setStatsError(e.message || "Statistics failed"); })
      .finally(() => { if (!cancelled) setStatsLoading(false); });
    return () => { cancelled = true; };
  }, [completedIds.join(","), period, win.split_date, win.start, win.end, win.ready]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    let cancelled = false;
    void loadAll(completedIds.map((id) => cachedPeriods(id, periodFreq))).then((loaded) => {
      if (!cancelled) setPeriods(new Map(loaded.map((p) => [p.run_id, p])));
    });
    return () => { cancelled = true; };
  }, [completedIds.join(","), periodFreq]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (equityMode !== "exposure") return;
    let cancelled = false;
    void loadAll(completedIds.map((id) => cachedStrategyExposure(id))).then((loaded) => {
      if (!cancelled) setExposures(new Map(loaded.map((p) => [p.run_id, p])));
    });
    return () => { cancelled = true; };
  }, [completedIds.join(","), equityMode]); // eslint-disable-line react-hooks/exhaustive-deps

  // Strategy names in engine order across the runs (curves cover old runs too).
  const strategyNames = useMemo(() => {
    const names: string[] = [];
    const add = (n: string) => { if (!names.includes(n)) names.push(n); };
    for (const row of stats) if (!row.is_portfolio && row.strategy) add(row.strategy);
    for (const id of completedIds) {
      for (const key of Object.keys(results.get(id)?.equity_series?.curves ?? {})) {
        const m = /^Strategy: (.*) \[alloc\]$/.exec(key);
        if (m) add(m[1]);
      }
    }
    return names;
  }, [stats, completedIds, results]);

  // One script's own slots; strategies of several scripts share a list of their own.
  const sleeveColor = useStrategyColors([...new Set(runs.map((r) => r.sessionId))].sort().join("|"), strategyNames);
  const colorFor = useCallback(
    (strategy: string, run: StrategyRunRef | undefined) => (!single && strategyFilter && run ? run.color : sleeveColor(strategy)),
    [single, strategyFilter, sleeveColor],
  );

  const allRows = useMemo(
    () => toStrategyRows(stats, runs, (row, run) => colorFor(row.strategy ?? "", run)),
    [stats, runs, colorFor],
  );
  const bodyRows = useMemo(
    () => allRows.filter((r) => r.strategy !== null && (!strategyFilter || r.strategy === strategyFilter)),
    [allRows, strategyFilter],
  );
  // Under the strategies: money no strategy owns (when there is any), then the whole book.
  const bookRows = useMemo(
    () => [...allRows.filter((r) => r.strategy === null && !r.isBook), ...allRows.filter((r) => r.isBook)],
    [allRows],
  );
  const trackers = useMemo(
    () => new Set(stats.filter((s) => s.is_tracker).map((s) => `${s.run_id}:${s.strategy}`)),
    [stats],
  );
  const visibleRows = useMemo(() => [...bodyRows, ...bookRows], [bodyRows, bookRows]);

  // Keep the focused strategy when the period changes (row keys include the period).
  const lastFocus = useRef<{ runId: string; strategy: string | null } | null>(null);
  const focusedRow = visibleRows.find((r) => r.key === focusedKey)
    ?? (lastFocus.current
      ? visibleRows.find((r) => r.runId === lastFocus.current!.runId && r.strategy === lastFocus.current!.strategy) ?? null
      : null);
  if (focusedRow) lastFocus.current = { runId: focusedRow.runId, strategy: focusedRow.strategy };
  useEffect(() => {
    if (focusedRow && focusedRow.key !== focusedKey) setFocusedKey(focusedRow.key);
  }, [focusedRow?.key]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    onFocusStrategy?.(focusedRow?.strategy ?? null, focusedRow);
  }, [focusedRow?.key, focusedRow?.metrics]); // eslint-disable-line react-hooks/exhaustive-deps

  const seriesKey = (runId: string, strategy: string) => `${runId}:${strategy}`;
  const isHidden = (runId: string, strategy: string) => hidden.has(seriesKey(runId, strategy));
  const toggleHidden = (runId: string, strategy: string) =>
    setHidden((prev) => {
      const next = new Set(prev);
      const key = seriesKey(runId, strategy);
      if (next.has(key)) next.delete(key); else next.add(key);
      return next;
    });

  const missingRuns = runs.filter((r) => results.has(r.runId) && saved[r.runId] === false);

  const tableColumns: DataColumn<StrategyRow>[] = useMemo(() => {
    const out: DataColumn<StrategyRow>[] = [
      {
        key: "_strategy",
        label: "Strategy",
        align: "left",
        text: rowName,
        fileText: (row) => (row.isBook ? BOOK_IN_FILES : rowName(row)),
        render: (row) => (
          <span className={`inline-flex items-center gap-1.5 ${row.strategy && isHidden(row.runId, row.strategy) ? "opacity-40" : ""}`}>
            {row.strategy && <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: row.color }} />}
            <span
              className={row.isBook ? "text-slate-100" : "text-slate-200"}
              title={row.strategy || row.isBook ? undefined : "Idle cash, interest and costs of the account that belong to no strategy"}
            >
              {rowName(row)}
            </span>
          </span>
        ),
      },
    ];
    if (!single) {
      out.push({
        key: "_run",
        label: "Run",
        align: "left",
        text: (row) => row.runLabel,
        render: (row) => {
          const run = runs.find((r) => r.runId === row.runId);
          return (
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="inline-block h-2 w-2 rounded-sm" style={{ backgroundColor: run?.color }} />
              <span className="text-slate-300">{row.runLabel}</span>
            </span>
          );
        },
      });
    }
    if (period === "year") out.push({ key: "_period", label: "Year", align: "left", text: (row) => row.period });
    for (const key of withPinnedFirst(columns, pinnedMetric)) {
      out.push(metricColumn(registry, key, (row) => cellValue(row, key), {
        headerExtra: <PinButton metricKey={key} label={metricMeta(registry, key).label} pinned={key === pinnedMetric} />,
      }));
    }
    out.push({
      key: "_contribution",
      label: "Contrib %",
      title: "Strategy Net Profit as a percent of the portfolio's (derived, not an engine metric). A tracker trades beside the account and has none.",
      value: (row) => row.contribution,
      polarity: "higher",
      text: (row) => (row.contribution === null ? "—" : `${row.contribution.toFixed(1)}%`),
    });
    out.push({
      key: "_corr",
      label: "Corr to book",
      title: "Correlation of the strategy's bar returns with the portfolio's (derived, not an engine metric).",
      value: (row) => row.corr,
      polarity: "neutral",
      text: (row) => (row.corr === null ? "—" : row.corr.toFixed(2)),
    });
    return out;
  }, [columns, pinnedMetric, registry, period, single, runs, hidden]); // eslint-disable-line react-hooks/exhaustive-deps

  const availableKeys = useMemo(() => [...new Set(stats.flatMap((s) => Object.keys(s.metrics ?? {})))], [stats]);

  const refocusTable = () => {
    requestAnimationFrame(() => rootRef.current?.querySelector<HTMLElement>("[role=grid]")?.focus());
  };

  const handleRowKey = useCallback((row: StrategyRow, event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === " " && row.strategy) {
      event.preventDefault();
      toggleHidden(row.runId, row.strategy);
    } else if (event.key === "Enter" && row.strategy) {
      onOpenStrategy?.(row.strategy);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const modes = single ? STRATEGY_EQUITY_MODES : STRATEGY_EQUITY_MODES.filter((m) => m !== "stacked");
      const s = store();
      const i = Math.max(0, modes.indexOf(s.strategyEquityMode));
      const step = event.key === "ArrowRight" ? 1 : -1;
      s.setStrategyEquityMode(modes[(i + step + modes.length) % modes.length]);
    }
  }, [single, onOpenStrategy, store]); // eslint-disable-line react-hooks/exhaustive-deps

  // Chart series: strategy curves from the stored equity (old runs included).
  const chartSeries: StrategySeries[] = useMemo(() => {
    const out: StrategySeries[] = [];
    for (const ref of runs) {
      const result = results.get(ref.runId);
      const es = result?.equity_series;
      if (!es) continue;
      const exposure = exposures.get(ref.runId);
      for (const name of strategyNames) {
        if (strategyFilter && name !== strategyFilter) continue;
        if (isHidden(ref.runId, name)) continue;
        const equity = es.curves[strategyCurveKey(name)];
        if (!equity) continue;
        const tracker = trackers.has(seriesKey(ref.runId, name));
        if (tracker && single && equityMode === "stacked") continue;  // it earns nothing for the account
        const shown = shownName(name, tracker);
        const values = exposure?.series[name];
        const focused = focusedRow?.runId === ref.runId && focusedRow?.strategy === name;
        const eq = clip(es.dates, equity);
        const ex = values ? clip(exposure!.dates, values) : null;
        const own = earned(es, strategyCurveKey(name));
        const returns = clip(es.dates, own.returns).values;
        if (eq.dates[0] !== es.dates[0]) returns[0] = 0;  // the bar before the period is where it starts from
        out.push({
          key: seriesKey(ref.runId, name),
          label: single ? shown : `${shown} · ${ref.label}`,
          color: colorFor(name, ref),
          focused,
          dates: eq.dates,
          equity: eq.values,
          earned: { ...own, returns },
          exposure: ex ? { dates: ex.dates, values: ex.values } : undefined,
        });
      }
    }
    return out;
  }, [runs, results, exposures, strategyNames, strategyFilter, hidden, focusedRow, single, colorFor, clip, trackers, equityMode]); // eslint-disable-line react-hooks/exhaustive-deps

  // What the percentages are of, once per distinct answer (an older run says so).
  const percentNotes = useMemo(() => {
    const notes = new Map<string, string[]>();
    for (const ref of runs) {
      const es = results.get(ref.runId)?.equity_series;
      if (!es || !saysPercentBase(es)) continue;
      const note = percentBaseLabel(es);
      notes.set(note, [...(notes.get(note) ?? []), ref.label]);
    }
    return [...notes].map(([note, labels]) => (single ? note : `${labels.join(", ")}: ${note}`));
  }, [runs, results, single]);

  const bookSeries: BookSeries[] = useMemo(() => {
    if (!single) return [];
    const es = results.get(runs[0]?.runId ?? "")?.equity_series;
    const equity = es?.curves.Combined ?? es?.curves.Portfolio;
    if (!es || !equity) return [];
    const eq = clip(es.dates, equity);
    return [{ label: BOOK, fileLabel: BOOK_IN_FILES, dates: eq.dates, equity: eq.values }];
  }, [single, results, runs, clip]);

  const itemName = (row: StrategyRow, book: string) =>
    `${row.strategy === null ? book : rowName(row)}${single ? "" : ` · ${row.runLabel}`}${period === "year" ? ` ${row.period}` : ""}`;
  const analysisItems: AnalysisItem[] = useMemo(
    () => visibleRows
      .filter((row) => row.isBook || (row.strategy !== null && !isHidden(row.runId, row.strategy)))
      .map((row) => ({
        key: row.key,
        label: itemName(row, BOOK),
        fileLabel: itemName(row, BOOK_IN_FILES),
        color: row.color,
        focused: row.key === focusedKey,
        metrics: row.metrics,
      })),
    [visibleRows, focusedKey, single, period, hidden], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const periodSeries: PeriodSeries[] = useMemo(
    () => chartSeries.flatMap((s) => {
      const [runId, ...rest] = s.key.split(":");
      const name = rest.join(":");
      const data = periods.get(runId);
      const values = data?.freq === periodFreq ? data.curves[strategyCurveKey(name)] : undefined;
      if (!values) return [];
      const keep = data!.periods.map((label, i) => [label, i] as const).filter(([label]) => !fixedWindow || labelInWindow(label, fixedWindow));
      return [{ key: s.key, label: s.label, color: s.color, focused: s.focused, periods: keep.map(([l]) => l), values: keep.map(([, i]) => values[i]) }];
    }),
    [chartSeries, periods, periodFreq, fixedWindow?.start, fixedWindow?.end], // eslint-disable-line react-hooks/exhaustive-deps
  );

  const focusItem = (key: string) => {
    const row = visibleRows.find((r) => r.key === key)
      ?? visibleRows.find((r) => r.strategy && seriesKey(r.runId, r.strategy) === key);
    if (row) {
      setFocusedKey(row.key);
      refocusTable();
    }
  };

  const matrix = () => tableMatrix(tableColumns, visibleRows);
  const handleCopy = async () => {
    const tsv = matrix().map((line) => line.join("\t")).join("\n");
    try {
      await navigator.clipboard.writeText(tsv);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      const [headers, ...body] = matrix();
      downloadCsv("strategies.csv", headers, body);
    }
  };
  const handleXlsx = () => {
    downloadXlsx(`strategies-${period}.xlsx`, [tableXlsxSheet("Strategies", tableColumns, visibleRows)]);
    setExportOpen(false);
  };
  const handleCsv = () => {
    const [headers, ...body] = matrix();
    downloadCsv(`strategies-${period}.csv`, headers, body);
    setExportOpen(false);
  };

  const modes = single ? STRATEGY_EQUITY_MODES : STRATEGY_EQUITY_MODES.filter((m) => m !== "stacked");
  const toolbarButton = "rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini font-medium text-slate-300 hover:text-white hover:border-slate-500 cursor-pointer disabled:opacity-40 disabled:cursor-default";
  const hasRows = visibleRows.length > 0;

  return (
    <div ref={rootRef} className="h-full flex flex-col min-h-0 bg-slate-950" data-testid="strategy-view">
      <div className="flex flex-wrap items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
        {toolbarLeading}
        {followsResults
          ? <span className="text-mini text-slate-500" data-testid="strategies-follow-period">Results period: {fixedWindow ? `${fixedWindow.start} → ${fixedWindow.end}` : "the whole run"}</span>
          : <PeriodControl scope={scopeKey} splitDate={splitDate} />}
        {!single && strategyNames.length > 0 && (
          <select
            aria-label="Strategy filter"
            value={strategyFilter}
            onChange={(e) => setStrategyFilter(e.target.value)}
            className="rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-mini text-slate-200 [color-scheme:dark]"
          >
            <option value="">All strategies</option>
            {strategyNames.map((n) => <option key={n} value={n}>{n}</option>)}
          </select>
        )}
        {statsLoading && <span className="text-mini text-slate-500 animate-pulse">updating…</span>}
        <div className="ml-auto flex items-center gap-1.5">
          <ColumnChooser registry={registry} availableKeys={availableKeys} columns={columns} onChange={(c) => store().setStrategyColumns(c)} />
          <button type="button" className={toolbarButton} disabled={!hasRows} onClick={() => void handleCopy()}>
            {copied ? "Copied" : "Copy"}
          </button>
          <div ref={exportRef} className="relative">
            <button
              type="button"
              aria-haspopup="menu"
              aria-expanded={exportOpen}
              className={`${toolbarButton} inline-flex items-center gap-1`}
              disabled={!hasRows}
              onClick={() => setExportOpen((v) => !v)}
            >
              Export <ChevronDown size={11} />
            </button>
            {exportOpen && (
              <div role="menu" className="absolute right-0 top-full mt-1 z-50 min-w-[170px] rounded border border-slate-700 bg-slate-900 py-1 shadow-xl">
                <button role="menuitem" type="button" onClick={handleCsv} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Table (CSV)</button>
                <button role="menuitem" type="button" onClick={handleXlsx} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Table (XLSX)</button>
                <button role="menuitem" type="button" onClick={() => { equityChartRef.current?.downloadPng(`strategies-${equityMode}`); setExportOpen(false); }} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Strategy chart (PNG)</button>
                {sidePanel.open && (
                  <button role="menuitem" type="button" onClick={() => { sideChartRef.current?.downloadPng(`strategies-${sidePanel.kind}`); setExportOpen(false); }} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Panel chart (PNG)</button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {notice}

      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-3">
        {single && strategyNames.length > 0 && (
          <div className="flex flex-wrap items-center gap-1.5" aria-label="Strategies shown in the charts">
            <span className="text-micro uppercase tracking-widest text-slate-500 mr-1">Strategies</span>
            {strategyNames.map((name) => {
              const off = isHidden(runs[0].runId, name);
              return (
                <button
                  key={name}
                  type="button"
                  aria-pressed={!off}
                  data-testid={`strategy-pill-${name}`}
                  onClick={() => toggleHidden(runs[0].runId, name)}
                  className={`flex items-center gap-1 px-2 py-0.5 rounded text-mini border cursor-pointer ${off ? "border-slate-800 text-slate-500 opacity-50" : "border-slate-700 bg-slate-900 text-slate-300"}`}
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: off ? "#475569" : colorFor(name, undefined) }} />
                  {shownName(name, trackers.has(seriesKey(runs[0].runId, name)))}
                </button>
              );
            })}
            {hidden.size > 0 && (
              <button type="button" onClick={() => setHidden(new Set())} className="text-micro text-slate-500 hover:text-slate-300 cursor-pointer ml-1">All</button>
            )}
          </div>
        )}

        <section className="rounded border border-slate-800 bg-slate-900/40">
          <header className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800">
            <h3 className="text-tiny font-semibold text-slate-200">Strategy statistics</h3>
            <span className="text-mini text-slate-500">
              rows = {single ? "strategies" : "strategy × run"}{period === "year" ? " × year" : ""} · engine metrics per strategy · gradient per column
            </span>
            <span className="ml-auto text-mini text-slate-500">↑↓ focus · Space hide · Enter trades · ←→ chart</span>
          </header>
          {statsError && <div className="px-3 py-1.5 text-mini text-red-400">{statsError}</div>}
          {missingRuns.length > 0 && (
            <div className="px-3 py-1.5 border-b border-slate-800 text-mini text-amber-300/90" role="note" data-testid="strategies-not-saved">
              {missingRuns.map((r) => r.label).join(", ")}: saved before per-strategy statistics were kept, so only the portfolio row is shown. Rerun to see them. The curves below come from the saved equity.
            </div>
          )}
          <DataTable
            columns={tableColumns}
            rows={bodyRows}
            footerRows={bookRows}
            rowKey={(row) => row.key}
            ariaLabel="Strategy statistics"
            focusedKey={focusedKey}
            onFocusChange={setFocusedKey}
            onRowKeyDown={handleRowKey}
            onRowDoubleClick={(row) => { if (row.strategy) onOpenStrategy?.(row.strategy); }}
            emptyText={runs.length === 0 ? (emptyHint ?? "Select runs to compare") : statsLoading ? "Loading statistics…" : "No completed runs selected"}
          />
          {percentNotes.length > 0 && <p className="px-3 py-1 text-mini text-slate-500 border-t border-slate-800" data-testid="percent-base">{percentNotes.join(" · ")}</p>}
          {single && <p className="px-3 py-1 text-mini text-slate-500 border-t border-slate-800">Click a strategy to see its stats and trades below; double-click opens the Trades tab.</p>}
        </section>

        {/* One below the other where the page is too narrow for both. */}
        <div className="@container">
        <div className={`grid grid-cols-1 gap-3 ${sidePanel.open ? "@4xl:grid-cols-[3fr_2fr]" : ""}`}>
          <div className="h-[360px]">
            <StrategyEquityChart
              series={chartSeries}
              book={bookSeries}
              mode={equityMode}
              modes={modes}
              onModeChange={(m: StrategyEquityMode) => store().setStrategyEquityMode(m)}
              chartRef={equityChartRef}
              shade={win.shade}
              extraTools={sidePanel.open ? undefined : <ShowPanelButton onClick={() => store().setSidePanel({ open: true })} />}
            />
          </div>
          {sidePanel.open && (
            <div className="h-[360px]">
              <AnalysisPanel
                state={sidePanel}
                onChange={(patch) => store().setSidePanel(patch)}
                registry={registry}
                items={analysisItems}
                periodSeries={periodSeries}
                freq={periodFreq}
                onFreqChange={(f) => store().setPeriodFreq(f)}
                onFocusItem={focusItem}
                chartRef={sideChartRef}
                noun="strategies"
              />
            </div>
          )}
        </div>
        </div>

        {children}
      </div>
    </div>
  );
}
