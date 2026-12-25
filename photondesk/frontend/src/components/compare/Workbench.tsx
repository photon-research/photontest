// The comparison workbench (Phase 1): one RealTest-style table across runs and
// portfolios plus equity and period-return charts. Used by the global Compare
// tab and by each portfolio's Runs sub-tab; the selection lives in
// compareStore under `scope`.

import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent } from "react";
import { ChevronDown, Star } from "lucide-react";
import DataTable, { tableMatrix, tableXlsxSheet, type DataColumn } from "@/components/common/DataTable";
import ColumnChooser from "./ColumnChooser";
import PinButton from "./PinButton";
import PeriodControl, { defaultSplitDate, periodWindow } from "./PeriodControl";
import { EquityChart, Segmented, type BenchmarkCurve, type ChartHandle, type ChartRun } from "./WorkbenchCharts";
import AnalysisPanel, { ShowPanelButton, type AnalysisItem, type PeriodSeries } from "./AnalysisPanel";
import StrategyView from "@/components/strategies/StrategyView";
import { cachedExposure, cachedPeriods, loadAll } from "./runDataCache";
import { getRunCached } from "@/stores/runCache";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import { scopeSessionId, useResultsViewStore } from "@/stores/resultsViewStore";
import { postStats, patchRunLabel } from "@/api/compare";
import { EQUITY_MODES, distinctRunColors, getScope, useCompareStore, withPinnedFirst, type RowMode, type ValueMode } from "@/stores/compareStore";
import { paletteFor } from "@/constants/seriesPalette";
import { useSettingsStore } from "@/stores/settingsStore";
import { metricColumn } from "@/utils/metricColumn";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { primaryCurveKey } from "@/utils/resultPeriod";
import { sharedReturns } from "@/utils/strategyStats";
import { earned } from "@/utils/returns";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import { useClickOutside } from "@/hooks/useClickOutside";
import type { RunResult } from "@/types/run";
import type { ConfigChange, RunExposure, RunPeriods, StatsRow } from "@/types/compare";


interface WorkbenchRow {
  key: string;
  runId: string;
  sessionId: string;
  runNumber: number;
  name: string;
  label: string;
  color: string;
  period: string;
  dates: string;
  metrics: Record<string, number | null>;
  states: Record<string, { status: string }>;
  changed: ConfigChange[];
  isBaseline: boolean;
  hidden: boolean;
}

function cellValue(row: WorkbenchRow, key: string): number | null {
  const v = row.metrics[key];
  if (typeof v === "number" && Number.isFinite(v)) return v;
  return row.states[key]?.status === "positive_infinity" ? Infinity : null;
}

function formatChange(change: ConfigChange): string {
  const short = (v: unknown) => {
    if (v === null || v === undefined) return "—";
    const s = typeof v === "string" ? v : JSON.stringify(v);
    return s.length > 24 ? `${s.slice(0, 23)}…` : s;
  };
  const key = change.key.replace(/^strategies\[([^\]]+)\]\./, "$1.");
  return `${key} ${short(change.to)}`;
}


interface Props {
  scope: string;
  sessionName: (sessionId: string) => string;
  /** Shown above the table, e.g. a run-in-progress line. */
  notice?: React.ReactNode;
  emptyHint?: string;
  /** Focus this run's row when `focusSignal` changes (the C key, a run landing). */
  focusRunId?: string | null;
  focusSignal?: number;
}

export default function Workbench({ scope, sessionName, notice, emptyHint, focusRunId, focusSignal }: Props) {
  const registry = useMetricRegistry();
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const palette = paletteFor(colorBlindSafe);
  const scopeState = useCompareStore((s) => getScope(s, scope));
  const columns = useCompareStore((s) => s.columns);
  const period = useCompareStore((s) => s.period);
  const valueMode = useCompareStore((s) => s.valueMode);
  const equityMode = useCompareStore((s) => s.equityMode);
  const periodFreq = useCompareStore((s) => s.periodFreq);
  const runColors = useCompareStore((s) => s.runColors);
  const sidePanel = useCompareStore((s) => s.sidePanel);
  const rowMode = useCompareStore((s) => s.rowMode);
  const pinnedMetric = useCompareStore((s) => s.pinnedMetric);
  const store = useCompareStore.getState;

  const { runs, baselineRunId, hidden } = scopeState;
  const runKey = runs.map((r) => r.runId).join(",");
  // One distinct colour per run in this view (B: two runs once shared a colour).
  const colors = useMemo(
    () => distinctRunColors(runColors, runs.map((r) => r.runId), palette),
    [runColors, runKey, palette], // eslint-disable-line react-hooks/exhaustive-deps
  );
  const colorOf = useCallback((runId: string) => colors.get(runId) ?? palette[0], [colors, palette]);

  const [results, setResults] = useState<Map<string, RunResult>>(new Map());
  const [stats, setStats] = useState<StatsRow[]>([]);
  const [statsError, setStatsError] = useState<string | null>(null);
  const [statsLoading, setStatsLoading] = useState(false);
  const [periods, setPeriods] = useState<Map<string, RunPeriods>>(new Map());
  const [exposures, setExposures] = useState<Map<string, RunExposure>>(new Map());
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const [editingRunId, setEditingRunId] = useState<string | null>(null);
  const [labels, setLabels] = useState<Record<string, string>>({});
  const [copied, setCopied] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const exportRef = useRef<HTMLDivElement>(null);
  useClickOutside(exportRef, () => setExportOpen(false));
  const equityChartRef = useRef<ChartHandle | null>(null);
  const sideChartRef = useRef<ChartHandle | null>(null);

  // Full results (equity curves, labels) for the selected runs.
  useEffect(() => {
    let cancelled = false;
    void Promise.all(
      runs.map((ref) => getRunCached(ref.sessionId, ref.runId).then((r) => r, () => null)),
    ).then((loaded) => {
      if (cancelled) return;
      const map = new Map<string, RunResult>();
      for (const r of loaded) if (r && r.status === "completed") map.set(r.id, r);
      setResults(map);
    });
    return () => { cancelled = true; };
  }, [runKey]); // eslint-disable-line react-hooks/exhaustive-deps

  // Optimize, Scan and Orders leave no equity curve: ticked, they are named and left out.
  const [completedIds, leftOut] = useMemo(() => {
    const loaded = runs.flatMap((r) => results.get(r.runId) ?? []);
    const without = loaded.filter((r) => !r.equity_series?.dates?.length);
    const words = (r: RunResult) => `#${r.run_number} ${(r.kind ?? "").replace(/^rts_(.)/, (_, c: string) => c.toUpperCase())}`;
    return [loaded.filter((r) => !without.includes(r)).map((r) => r.id), without.map(words).join(", ")];
  }, [runs, results]);
  const splitDate = scopeState.splitDate ?? defaultSplitDate([...results.values()]);
  const win = periodWindow(period, splitDate, scopeState.customStart ?? null, scopeState.customEnd ?? null);

  // Engine metrics for the chosen period. Previous numbers stay until new ones arrive.
  useEffect(() => {
    if (rowMode !== "runs") return;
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
      baseline_run_id: baselineRunId && completedIds.includes(baselineRunId) ? baselineRunId : null,
    })
      .then((response) => {
        if (cancelled) return;
        setStats(response.rows);
        setStatsError(null);
      })
      .catch((e: Error) => { if (!cancelled) setStatsError(e.message || "Statistics failed"); })
      .finally(() => { if (!cancelled) setStatsLoading(false); });
    return () => { cancelled = true; };
  }, [completedIds.join(","), period, win.split_date, win.start, win.end, win.ready, baselineRunId, rowMode]); // eslint-disable-line react-hooks/exhaustive-deps

  // Period returns per run.
  useEffect(() => {
    let cancelled = false;
    void loadAll(completedIds.map((id) => cachedPeriods(id, periodFreq))).then((loaded) => {
      if (cancelled) return;
      setPeriods(new Map(loaded.map((p) => [p.run_id, p])));
    });
    return () => { cancelled = true; };
  }, [completedIds.join(","), periodFreq]); // eslint-disable-line react-hooks/exhaustive-deps

  // Exposure series only when that chart is shown.
  useEffect(() => {
    if (equityMode !== "exposure") return;
    let cancelled = false;
    void loadAll(completedIds.map((id) => cachedExposure(id))).then((loaded) => {
      if (cancelled) return;
      setExposures(new Map(loaded.map((p) => [p.run_id, p])));
    });
    return () => { cancelled = true; };
  }, [completedIds.join(","), equityMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const runName = useCallback(
    (runId: string): { name: string; label: string; number: number; sessionId: string } => {
      const result = results.get(runId);
      const ref = runs.find((r) => r.runId === runId);
      const sessionId = result?.session_id ?? ref?.sessionId ?? "";
      return {
        name: sessionName(sessionId),
        label: labels[runId] ?? result?.label ?? "",
        number: result?.run_number ?? 0,
        sessionId,
      };
    },
    [results, runs, labels, sessionName],
  );

  const rows: WorkbenchRow[] = useMemo(
    () => stats.map((row) => {
      const info = runName(row.run_id);
      return {
        // Unique even while rows of the previous period are still shown.
        key: `${row.run_id}:${row.period}`,
        runId: row.run_id,
        sessionId: info.sessionId,
        runNumber: info.number,
        name: info.name,
        label: info.label,
        color: colorOf(row.run_id),
        period: row.period,
        dates: row.start && row.end ? `${row.start} → ${row.end}` : "—",
        metrics: row.metrics ?? {},
        states: row.metric_states ?? {},
        changed: row.changed ?? [],
        isBaseline: row.run_id === baselineRunId,
        hidden: hidden.includes(row.run_id),
      };
    }),
    [stats, runName, colorOf, baselineRunId, hidden],
  );

  const baselineSessionId = runs.find((r) => r.runId === baselineRunId)?.sessionId ?? null;

  // Baseline values per period label, for the Δ view.
  const baselineByPeriod = useMemo(() => {
    const map = new Map<string, WorkbenchRow>();
    for (const row of rows) if (row.isBaseline) map.set(row.period, row);
    return map;
  }, [rows]);

  const availableKeys = useMemo(
    () => [...new Set(stats.flatMap((s) => Object.keys(s.metrics ?? {})))],
    [stats],
  );

  const rootRef = useRef<HTMLDivElement>(null);
  const refocusTable = () => {
    requestAnimationFrame(() => rootRef.current?.querySelector<HTMLElement>("[role=grid]")?.focus());
  };

  const editingRef = useRef<string | null>(null);
  editingRef.current = editingRunId;

  const saveLabel = useCallback(async (runId: string, text: string) => {
    // Enter saves and unmounts the input; its blur must not save again.
    if (editingRef.current !== runId) return;
    editingRef.current = null;
    setEditingRunId(null);
    refocusTable();
    const trimmed = text.trim();
    setLabels((current) => ({ ...current, [runId]: trimmed }));
    try {
      const saved = await patchRunLabel(runId, { label: trimmed });
      const cached = results.get(runId);
      if (cached) cached.label = saved.label;
    } catch {
      setLabels((current) => {
        const next = { ...current };
        delete next[runId];
        return next;
      });
    }
  }, [results]);

  const tableColumns: DataColumn<WorkbenchRow>[] = useMemo(() => {
    const runText = (row: WorkbenchRow) =>
      `${row.name} #${row.runNumber}${row.label ? ` · ${row.label}` : ""}${row.isBaseline ? " (base)" : ""}`;
    const leading: DataColumn<WorkbenchRow>[] = [
      {
        key: "_run",
        label: "Run",
        align: "left",
        text: runText,
        render: (row) => (
          <span className={`inline-flex items-center gap-1.5 ${row.hidden ? "opacity-40" : ""}`}>
            <span aria-hidden="true" className="inline-block h-2.5 w-2.5 rounded-full flex-shrink-0" style={{ backgroundColor: row.color }} />
            {editingRunId === row.runId ? (
              <input
                autoFocus
                aria-label="Run label"
                defaultValue={row.label}
                placeholder="label"
                maxLength={80}
                onClick={(e) => e.stopPropagation()}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") void saveLabel(row.runId, e.currentTarget.value);
                  if (e.key === "Escape") {
                    setEditingRunId(null);
                    refocusTable();
                  }
                }}
                onBlur={(e) => void saveLabel(row.runId, e.currentTarget.value)}
                className="w-36 rounded border border-indigo-500/60 bg-slate-950 px-1 py-0 text-tiny text-slate-100 focus:outline-none"
              />
            ) : (
              <span title="Double-click or F2 to rename">
                <span className="text-slate-200">{row.name}</span>
                <span className="text-slate-500"> #{row.runNumber}</span>
                {row.label && <span className="text-indigo-300"> · {row.label}</span>}
              </span>
            )}
            {row.isBaseline && (
              <span title="Baseline (B)" className="inline-flex items-center text-amber-300">
                <Star size={10} fill="currentColor" aria-hidden="true" />
                <span className="sr-only">baseline</span>
              </span>
            )}
          </span>
        ),
      },
    ];
    if (period === "year") {
      leading.push({ key: "_period", label: "Year", align: "left", text: (row) => row.period });
    }
    leading.push({
      key: "_changed",
      label: "Changed",
      align: "left",
      title: "Config changes against the baseline run (B sets the baseline).",
      text: (row) => {
        if (row.isBaseline) return "baseline";
        if (!baselineRunId) return "";
        if (baselineSessionId && row.sessionId !== baselineSessionId) return "other portfolio";
        return row.changed.length === 0 ? "no change" : row.changed.map(formatChange).join(", ");
      },
      className: "max-w-[260px] truncate",
      render: (row) => {
        if (row.isBaseline) return <span className="text-slate-500">baseline</span>;
        if (!baselineRunId) return <span className="text-slate-500">—</span>;
        // Opens the settings and script diff from the baseline to this run.
        const link = (content: React.ReactNode, title: string) => (
          <button
            type="button"
            title={`${title}\n\nClick: show the script diff from the baseline`}
            aria-label={`What changed in run ${row.runNumber} since the baseline`}
            onClick={(e) => {
              e.stopPropagation();
              useRunHistoryStore.getState().openDiff(baselineRunId, row.runId);
            }}
            className="max-w-full truncate text-left font-mono text-mini underline decoration-slate-700 decoration-dotted underline-offset-2 hover:decoration-indigo-400 cursor-pointer"
          >
            {content}
          </button>
        );
        if (row.changed.length === 0) return link(<span className="text-slate-500">no change</span>, "Same settings as the baseline");
        const full = row.changed.map((c) => `${c.key}: ${JSON.stringify(c.from)} → ${JSON.stringify(c.to)}`).join("\n");
        if (baselineSessionId && row.sessionId !== baselineSessionId) {
          return link(<span className="text-slate-500">other portfolio</span>, full);
        }
        const shown = row.changed.slice(0, 2).map(formatChange).join(", ");
        return link(
          <span className="text-slate-400">
            {shown}
            {row.changed.length > 2 && <span className="text-slate-500"> +{row.changed.length - 2}</span>}
          </span>,
          full,
        );
      },
    });
    leading.push({ key: "_dates", label: "Dates", align: "left", text: (row) => row.dates, className: "font-mono text-mini text-slate-400" });

    const metricCols = withPinnedFirst(columns, pinnedMetric).map((key): DataColumn<WorkbenchRow> => {
      const meta = metricMeta(registry, key);
      const pinned = key === pinnedMetric;
      const pinButton = <PinButton metricKey={key} label={meta.label} pinned={pinned} />;
      const plain = metricColumn<WorkbenchRow>(registry, key, (row) => cellValue(row, key), { headerExtra: pinButton });
      if (valueMode === "delta") {
        const delta = (row: WorkbenchRow): number | null => {
          const base = baselineByPeriod.get(row.period);
          if (!base || row.isBaseline) return null;
          const a = cellValue(row, key);
          const b = cellValue(base, key);
          if (a === null || b === null || !Number.isFinite(a) || !Number.isFinite(b)) return null;
          return a - b;
        };
        const change = (row: WorkbenchRow, format: (v: number) => string) => {
          const d = delta(row);
          return d === null ? "—" : `${d > 0 ? "+" : d < 0 ? "-" : ""}${format(Math.abs(d))}`;
        };
        return {
          ...plain,
          label: `Δ ${meta.label}`,
          fileLabel: `Δ ${meta.fileLabel}`,
          value: delta,
          text: (row) => (row.isBaseline ? plain.text(row) : change(row, meta.format)),
          fileText: (row) => (row.isBaseline ? plain.fileText!(row) : change(row, meta.fileFormat)),
        };
      }
      return plain;
    });
    return [...leading, ...metricCols];
  }, [columns, pinnedMetric, registry, valueMode, baselineByPeriod, period, baselineRunId, baselineSessionId, editingRunId, saveLabel]);

  const handleRowKey = useCallback((row: WorkbenchRow, event: KeyboardEvent<HTMLDivElement>) => {
    const s = store();
    if (event.key === " ") {
      event.preventDefault();
      s.toggleHidden(scope, row.runId);
    } else if (event.key === "b" || event.key === "B") {
      // In a portfolio's Runs tab, B pins (or unpins) that portfolio's baseline.
      const portfolio = scopeSessionId(scope);
      const next = getScope(s, scope).baselineRunId === row.runId ? null : row.runId;
      if (portfolio) void useResultsViewStore.getState().setBaseline(portfolio, next).catch(() => {});
      else s.setBaseline(scope, row.runId);
    } else if (event.key === "F2") {
      event.preventDefault();
      setEditingRunId(row.runId);
    } else if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
      event.preventDefault();
      const i = EQUITY_MODES.indexOf(s.equityMode);
      const step = event.key === "ArrowRight" ? 1 : -1;
      s.setEquityMode(EQUITY_MODES[(i + step + EQUITY_MODES.length) % EQUITY_MODES.length]);
    } else if (event.key === "Delete") {
      s.removeRun(scope, row.runId);
    }
  }, [scope, store]);

  const focusedRunId = rows.find((r) => r.key === focusedKey)?.runId ?? null;

  const chartRuns: ChartRun[] = useMemo(
    () => runs
      .filter((ref) => results.has(ref.runId) && !hidden.includes(ref.runId))
      .map((ref) => {
        const result = results.get(ref.runId)!;
        const series = result.equity_series;
        const key = series ? primaryCurveKey(series.curves) : null;
        const info = runName(ref.runId);
        return {
          runId: ref.runId,
          label: `${info.name} #${info.number}${info.label ? ` ${info.label}` : ""}`,
          color: colorOf(ref.runId),
          dates: result.equity_series?.dates ?? [],
          earned: series && key ? earned(series, key) : { returns: [], added: false },
          focused: ref.runId === focusedRunId,
        };
      }),
    [runs, results, hidden, runName, colorOf, focusedRunId],
  );

  // On the days of the statistics above, in the order the runs were ticked.
  const correlation = useMemo(
    () => sharedReturns(sidePanel.kind !== "correlation" ? [] : chartRuns.flatMap(({ runId, label }, i) => {
      const series = results.get(runId)?.equity_series;
      const own = stats.filter((row) => row.run_id === runId);
      const taken = chartRuns.findIndex((run) => run.label === label) < i;
      return series ? [{ label: taken ? `${label} (${i + 1})` : label, series, start: own[0]?.start, end: own[own.length - 1]?.end }] : [];
    })),
    [chartRuns, results, stats, sidePanel.kind],
  );

  const benchmarks: BenchmarkCurve[] = useMemo(() => {
    const seen = new Set<string>();
    const out: BenchmarkCurve[] = [];
    for (const ref of runs) {
      if (hidden.includes(ref.runId)) continue;
      const es = results.get(ref.runId)?.equity_series;
      if (!es) continue;
      for (const name of Object.keys(es.curves)) {
        if (!name.toLowerCase().startsWith("benchmark") || seen.has(name)) continue;
        seen.add(name);
        out.push({ label: name, dates: es.dates, earned: earned(es, name) });
      }
    }
    return out;
  }, [runs, results, hidden]);

  const analysisItems: AnalysisItem[] = useMemo(
    () => rows
      .filter((row) => !row.hidden)
      .map((row) => ({
        key: row.key,
        label: `${row.name} #${row.runNumber}${row.label ? ` ${row.label}` : ""}${period === "year" ? ` ${row.period}` : ""}`,
        color: row.color,
        focused: row.key === focusedKey,
        metrics: row.metrics,
      })),
    [rows, focusedKey, period],
  );

  const periodSeries: PeriodSeries[] = useMemo(
    () => chartRuns.flatMap((run) => {
      const data = periods.get(run.runId);
      if (!data || data.freq !== periodFreq || !data.primary) return [];
      return [{ key: run.runId, label: run.label, color: run.color, focused: run.focused, periods: data.periods, values: data.curves[data.primary] ?? [] }];
    }),
    [chartRuns, periods, periodFreq],
  );

  // Focus a run's row on request (C key, a run landing); waits for its stats row.
  const pendingFocusRef = useRef<string | null>(null);
  useEffect(() => {
    if (!focusSignal || !focusRunId) return;
    pendingFocusRef.current = focusRunId;
  }, [focusSignal, focusRunId]);
  useEffect(() => {
    const runId = pendingFocusRef.current;
    if (!runId) return;
    const row = rows.find((r) => r.runId === runId);
    if (!row) return;
    pendingFocusRef.current = null;
    setFocusedKey(row.key);
    refocusTable();
  }, [rows, focusSignal]); // eslint-disable-line react-hooks/exhaustive-deps

  const focusItem = (key: string) => {
    const row = rows.find((r) => r.key === key) ?? rows.find((r) => r.runId === key);
    if (row) {
      setFocusedKey(row.key);
      refocusTable();
    }
  };

  const sortedForExport = () => tableMatrix(tableColumns, rows);

  const handleCopy = async () => {
    const tsv = sortedForExport().map((line) => line.join("\t")).join("\n");
    try {
      await navigator.clipboard.writeText(tsv);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard unavailable (insecure context): fall back to CSV download.
      const [headers, ...body] = sortedForExport();
      downloadCsv("comparison.csv", headers, body);
    }
  };

  const handleXlsx = () => {
    downloadXlsx(`comparison-${period}.xlsx`, [tableXlsxSheet("Comparison", tableColumns, rows)]);
    setExportOpen(false);
  };

  const handleCsv = () => {
    const [headers, ...body] = sortedForExport();
    downloadCsv(`comparison-${period}.csv`, headers, body);
    setExportOpen(false);
  };

  const rowsSwitch = (
    <Segmented
      ariaLabel="Table rows"
      options={["runs", "strategies"] as RowMode[]}
      value={rowMode}
      onChange={(m) => store().setRowMode(m)}
      label={(m) => (m === "runs" ? "Runs" : "Strategies")}
    />
  );

  const toolbarButton = "rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini font-medium text-slate-300 hover:text-white hover:border-slate-500 cursor-pointer disabled:opacity-40 disabled:cursor-default";

  return (
    <div ref={rootRef} className="h-full flex flex-col min-h-0 bg-slate-950" data-testid="workbench" data-scope={scope}>
      {rowMode === "strategies" ? (
        <StrategyView
          runs={runs
            .filter((ref) => completedIds.includes(ref.runId))
            .map((ref) => {
              const info = runName(ref.runId);
              return {
                runId: ref.runId,
                sessionId: ref.sessionId,
                label: `${info.name} #${info.number}${info.label ? ` ${info.label}` : ""}`,
                color: colorOf(ref.runId),
              };
            })}
          scopeKey={scope}
          toolbarLeading={rowsSwitch}
          notice={notice}
          emptyHint={emptyHint}
        />
      ) : (
      <>
      <div className="flex flex-wrap items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
        {rowsSwitch}
        <PeriodControl scope={scope} splitDate={splitDate} />
        <Segmented
          ariaLabel="Value mode"
          options={["values", "delta"] as ValueMode[]}
          value={valueMode}
          onChange={(m) => store().setValueMode(m)}
          label={(m) => (m === "values" ? "Values" : "Δ vs base")}
        />
        {valueMode === "delta" && !baselineRunId && (
          <span className="text-mini text-amber-400">Pick a baseline: focus a row and press B</span>
        )}
        {statsLoading && <span className="text-mini text-slate-500 animate-pulse">updating…</span>}
        <div className="ml-auto flex items-center gap-1.5">
          <ColumnChooser registry={registry} availableKeys={availableKeys} columns={columns} onChange={(c) => store().setColumns(c)} />
          <button type="button" className={toolbarButton} disabled={rows.length === 0} onClick={() => void handleCopy()}>
            {copied ? "Copied" : "Copy"}
          </button>
          <div ref={exportRef} className="relative">
            <button
              type="button"
              aria-haspopup="menu"
              aria-expanded={exportOpen}
              className={`${toolbarButton} inline-flex items-center gap-1`}
              disabled={rows.length === 0}
              onClick={() => setExportOpen((v) => !v)}
            >
              Export <ChevronDown size={11} />
            </button>
            {exportOpen && (
              <div role="menu" className="absolute right-0 top-full mt-1 z-50 min-w-[170px] rounded border border-slate-700 bg-slate-900 py-1 shadow-xl">
                <button role="menuitem" type="button" onClick={handleCsv} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Table (CSV)</button>
                <button role="menuitem" type="button" onClick={handleXlsx} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Table (XLSX)</button>
                <button role="menuitem" type="button" onClick={() => { equityChartRef.current?.downloadPng(`equity-${equityMode}`); setExportOpen(false); }} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Equity chart (PNG)</button>
                {sidePanel.open && sidePanel.kind !== "correlation" && (
                  <button role="menuitem" type="button" onClick={() => { sideChartRef.current?.downloadPng(sidePanel.kind === "periods" ? `period-returns-${periodFreq}` : sidePanel.kind); setExportOpen(false); }} className="block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800">Panel chart (PNG)</button>
                )}
              </div>
            )}
          </div>
        </div>
      </div>

      {notice}

      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-3">
        <section className="rounded border border-slate-800 bg-slate-900/40">
          <header className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800">
            <h3 className="text-tiny font-semibold text-slate-200">Statistics</h3>
            <span className="text-mini text-slate-500">
              rows = {period === "year" ? "run × year" : "runs"} · engine metrics · gradient per column
            </span>
            <span className="ml-auto text-mini text-slate-500">↑↓ focus · Space hide · B baseline · F2 rename · ←→ chart</span>
          </header>
          {statsError && <div className="px-3 py-1.5 text-mini text-red-400">{statsError}</div>}
          {leftOut && <div className="px-3 py-1.5 text-mini text-slate-400">Left out, no curve: {leftOut}</div>}
          <DataTable
            columns={tableColumns}
            rows={rows}
            rowKey={(row) => row.key}
            ariaLabel="Run comparison statistics"
            focusedKey={focusedKey}
            onFocusChange={setFocusedKey}
            onRowKeyDown={handleRowKey}
            onRowDoubleClick={(row) => setEditingRunId(row.runId)}
            rowClassName={(row) => (row.hidden ? "opacity-60" : "")}
            emptyText={runs.length === 0 ? (emptyHint ?? "Select runs to compare") : statsLoading ? "Loading statistics…" : "No completed runs selected"}
          />
        </section>

        {/* One below the other where the page is too narrow for both. */}
        <div className="@container">
        <div className={`grid grid-cols-1 gap-3 ${sidePanel.open ? "@4xl:grid-cols-[3fr_2fr]" : ""}`}>
          <div className="h-[340px]">
            <EquityChart
              runs={chartRuns}
              benchmarks={benchmarks}
              mode={equityMode}
              onModeChange={(m) => store().setEquityMode(m)}
              exposures={exposures}
              shade={win.shade}
              chartRef={equityChartRef}
              extraTools={sidePanel.open ? undefined : <ShowPanelButton onClick={() => store().setSidePanel({ open: true })} />}
            />
          </div>
          {sidePanel.open && (
            <div className="h-[340px]">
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
                noun="runs"
                correlation={correlation}
              />
            </div>
          )}
        </div>
        </div>
      </div>
      </>
      )}
    </div>
  );
}
