import { useEffect, useMemo, useState, useCallback, useRef } from "react";
import { fixed } from "@/utils/metricFormat";
import { ChevronUp, ChevronDown } from "lucide-react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { useTableKeyboardNav } from "@/hooks/useTableKeyboardNav";
import { gradientNorms, type DataColumn } from "@/components/common/DataTable";
import { gradientBg } from "@/utils/gradient";
import { useMetricRegistry, type ResolvedRegistry } from "@/utils/metricRegistry";
import type { OptimizeDirection, OptimizeTrialSummary } from "@/types/optimize";

interface Props {
  trials: OptimizeTrialSummary[];
  /** Highlight the run backing the best trial (best_run_id), if known. */
  bestRunId?: string | null;
  /**
   * Objective direction (§4.a). `"min"` means a LOWER objective is better, so the
   * default objective sort puts the lowest score on top. Defaults to `"max"`.
   */
  direction?: OptimizeDirection;
  onRowClick?: (trialId: number) => void;
}

// A leaderboard column. Metric columns are PAIRED — one logical metric renders
// an IS sub-column and an OOS sub-column side by side (§5.1: grouped by metric,
// never OOS-only).
interface MetricCol {
  /** Metric key as it appears in `trial.metrics` (e.g. "Sharpe"). */
  key: string;
  /** Display label: the registry label, else the title-cased key. */
  label: string;
  /** Registry description for the header tooltip ("" when unknown). */
  description: string;
  polarity: "higher" | "lower" | "neutral";
  format: (v: number) => string;
}

// Title-case a metric key for display when it carries no nicer label.
function prettify(key: string): string {
  return key
    .split(/[_\s]+/)
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : w))
    .join(" ");
}

// Collect the union of metric keys across all trials, preserving first-seen
// order so the leaderboard columns are stable and deterministic.
function collectMetricCols(trials: OptimizeTrialSummary[], registry: ResolvedRegistry): MetricCol[] {
  const seen = new Map<string, MetricCol>();
  for (const t of trials) {
    for (const key of Object.keys(t.metrics ?? {})) {
      if (seen.has(key)) continue;
      const meta = registry.byKey.get(key);
      seen.set(key, {
        key,
        label: meta?.label ?? prettify(key),
        description: meta?.description ?? "",
        polarity: meta?.polarity ?? "neutral",
        format: meta?.format ?? ((v) => fixed(v, 2)),
      });
    }
  }
  return [...seen.values()];
}

function collectParamPaths(trials: OptimizeTrialSummary[]): string[] {
  const seen = new Set<string>();
  for (const t of trials) {
    for (const k of Object.keys(t.config ?? {})) seen.add(k);
  }
  return [...seen];
}

function fmtValue(v: number | null, format: (v: number) => string): string {
  if (v === null) return "—";
  if (v === Infinity) return "∞";
  if (v === -Infinity) return "-∞";
  return format(v);
}

// The objective score gets one extra digit of precision than the per-metric
// IS/OOS cells: it's the optimizer's ranking quantity (often a composite like
// car_mdd) and the finer resolution keeps near-ties distinguishable.
function fmtObjective(v: number | null | undefined): string {
  return v === null || v === undefined ? "—" : fixed(v, 3);
}

// Sort key: "objective", or "<metricKey>.oos" / "<metricKey>.is" for a paired
// metric column.
type Side = "full" | "is" | "oos";

function metricValue(t: OptimizeTrialSummary, key: string, side: Side): number | null {
  const pair = t.metrics?.[key];
  const v = pair?.[side];
  return v === null || v === undefined ? null : v;
}

/**
 * Trials leaderboard (§5.1): a sortable table with PAIRED IS/OOS metric columns
 * grouped by metric, plus the trial's objective and parameter config. Sorting
 * defaults to the objective (best trial on top); clicking a metric's IS/OOS
 * header re-sorts on that side.
 */
export default function ExperimentLeaderboard({ trials, bestRunId, direction = "max", onRowClick }: Props) {
  const registry = useMetricRegistry();
  const metricCols = useMemo(() => collectMetricCols(trials, registry), [trials, registry]);
  const paramPaths = useMemo(() => collectParamPaths(trials), [trials]);

  // For a "min" objective a lower score is better, so the default objective sort
  // ascends (lowest on top); for "max" it descends (highest on top).
  const objectiveAscending = direction === "min";
  const [sortBy, setSortBy] = useState<string>("objective");
  const [ascending, setAscending] = useState(objectiveAscending);

  const handleSort = useCallback((key: string) => {
    setSortBy((prev) => {
      if (prev === key) {
        setAscending((a) => !a);
        return prev;
      }
      // New column: pick the "best on top" default. The objective honors its
      // direction (min → ascending); metric columns stay descending.
      setAscending(key === "objective" ? objectiveAscending : false);
      return key;
    });
  }, [objectiveAscending]);

  const sorted = useMemo(() => {
    const getVal = (t: OptimizeTrialSummary): number | null => {
      if (sortBy === "objective") return t.objective ?? null;
      const [key, side] = sortBy.split("::");
      return metricValue(t, key, side as Side);
    };
    const rows = [...trials];
    rows.sort((a, b) => {
      const av = getVal(a);
      const bv = getVal(b);
      // Push nulls (failed / missing) to the bottom regardless of direction.
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      return ascending ? av - bv : bv - av;
    });
    return rows;
  }, [trials, sortBy, ascending]);

  // Polarity gradient per sortable column (objective by its direction, metrics
  // by their registry polarity), computed over all sorted rows, like DataTable.
  const norms = useMemo(() => {
    const columns: DataColumn<OptimizeTrialSummary>[] = [
      { key: "objective", label: "Objective", text: () => "", value: (t) => t.objective ?? null, polarity: direction === "min" ? "lower" : "higher" },
      ...metricCols.flatMap((col) =>
        (["full", "is", "oos"] as const).map((side): DataColumn<OptimizeTrialSummary> => ({
          key: `${col.key}::${side}`,
          label: col.label,
          text: () => "",
          value: (t) => metricValue(t, col.key, side),
          polarity: col.polarity,
        })),
      ),
    ];
    return new Map(columns.map((c) => [c.key, gradientNorms(sorted, c)]));
  }, [direction, metricCols, sorted]);
  const shade = (key: string, index: number) => {
    const norm = norms.get(key)?.[index] ?? null;
    return norm === null ? undefined : { backgroundColor: gradientBg(norm) };
  };

  // Optimizations may contain up to 5,000 compact trial summaries. Keep the
  // ordinary small table simple, but virtualize larger result sets so the DOM
  // remains bounded while sorting and keyboard selection still use all rows.
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const virtualized = sorted.length > 200;
  const rowVirtualizer = useVirtualizer({
    count: virtualized ? sorted.length : 0,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 24,
    overscan: 12,
  });
  const virtualRows = rowVirtualizer.getVirtualItems();
  const totalSize = rowVirtualizer.getTotalSize();
  const paddingTop = virtualRows.length > 0 ? virtualRows[0].start : 0;
  const paddingBottom =
    virtualRows.length > 0 ? totalSize - virtualRows[virtualRows.length - 1].end : 0;
  const activate = useCallback(
    (index: number) => {
      const trial = sorted[index];
      if (trial) onRowClick?.(trial.trial_id);
    },
    [onRowClick, sorted],
  );
  const { activeIndex, setActiveIndex, handleKeyDown } = useTableKeyboardNav(
    sorted.length,
    activate,
  );
  useEffect(() => {
    if (virtualized && sorted.length > 0) {
      rowVirtualizer.scrollToIndex(activeIndex, { align: "auto" });
    }
  }, [activeIndex, rowVirtualizer, sorted.length, virtualized]);

  if (trials.length === 0) {
    return (
      <div className="flex items-center justify-center py-4 text-tiny text-slate-500">
        No trials yet
      </div>
    );
  }

  const paramLabels = paramPaths.map((p) => p.split(".").pop() ?? p);

  function sortIcon(key: string) {
    if (sortBy !== key) return null;
    return (
      <span className="ml-0.5 inline-flex items-center align-middle text-indigo-300" aria-hidden="true">
        {ascending ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
      </span>
    );
  }
  const ariaSort = (key: string) => (sortBy === key ? (ascending ? "ascending" : "descending") : "none");
  const sortTh = "px-2 py-1 text-right font-semibold text-slate-300 whitespace-nowrap cursor-pointer select-none hover:text-white";

  const totalCols = 2 + paramPaths.length + metricCols.length * 3;
  const displayedRows = virtualized
    ? virtualRows.map((row) => ({ index: row.index, trial: sorted[row.index], virtualRow: row }))
    : sorted.map((trial, index) => ({ index, trial, virtualRow: null }));
  const cell = "px-2 py-1 text-right font-mono tabular-nums whitespace-nowrap";

  return (
    <div
      ref={scrollRef}
      role="grid"
      tabIndex={0}
      aria-label="Optimization trials"
      onKeyDown={handleKeyDown}
      className="overflow-auto max-h-[32rem] outline-none focus-visible:ring-1 focus-visible:ring-indigo-500/50"
      data-testid="experiment-leaderboard"
    >
      <table className="w-full text-mini border-collapse">
        <thead className="sticky top-0 z-10 bg-slate-900">
          {/* Top header row groups paired metric columns under one metric label. */}
          <tr className="border-b border-slate-800/60">
            <th scope="col" className="px-2 py-1 text-left font-semibold text-slate-300" rowSpan={2}>#</th>
            {paramLabels.map((label, i) => (
              <th key={paramPaths[i]} scope="col" className="px-2 py-1 text-left font-semibold text-slate-300 whitespace-nowrap" rowSpan={2}>{label}</th>
            ))}
            <th scope="col" className={sortTh} rowSpan={2} aria-sort={ariaSort("objective")} onClick={() => handleSort("objective")}>
              Objective{sortIcon("objective")}
            </th>
            {metricCols.map((col) => (
              <th
                key={col.key}
                scope="colgroup"
                title={col.description || undefined}
                className="px-2 py-0.5 text-center font-semibold text-slate-300 border-l border-slate-800/60"
                colSpan={3}
              >
                {col.label}
              </th>
            ))}
          </tr>
          <tr className="border-b border-slate-700">
            {metricCols.map((col) =>
              (["full", "is", "oos"] as const).map((side) => {
                const key = `${col.key}::${side}`;
                return (
                  <th
                    key={key}
                    scope="col"
                    aria-sort={ariaSort(key)}
                    className={`${sortTh} ${side === "oos" ? "" : "border-l border-slate-800/60"}`}
                    onClick={() => handleSort(key)}
                  >
                    {col.label} {side === "full" ? "Full" : side.toUpperCase()}{sortIcon(key)}
                  </th>
                );
              }),
            )}
          </tr>
        </thead>
        <tbody>
          {paddingTop > 0 && (
            <tr aria-hidden="true">
              <td colSpan={totalCols} style={{ height: paddingTop, padding: 0, border: 0 }} />
            </tr>
          )}
          {displayedRows.map(({ trial: t, index: idx, virtualRow }) => (
            <tr
              key={t.trial_id}
              data-index={idx}
              aria-selected={idx === activeIndex}
              ref={virtualRow ? rowVirtualizer.measureElement : undefined}
              className={`border-b border-slate-800 ${onRowClick ? "cursor-pointer" : ""} ${
                idx === activeIndex ? "outline outline-1 -outline-offset-1 outline-indigo-400/70 bg-indigo-500/5" : "hover:bg-slate-800/40"
              }`}
              onClick={() => {
                setActiveIndex(idx);
                onRowClick?.(t.trial_id);
              }}
            >
              <td className="px-2 py-1 text-slate-500">{idx + 1}</td>
              {paramPaths.map((p) => (
                <td key={p} className="px-2 py-1 text-slate-300 whitespace-nowrap">{String(t.config?.[p] ?? "")}</td>
              ))}
              <td className={`${cell} ${t.objective == null ? "text-slate-500" : "text-slate-200"}`} style={shade("objective", idx)}>
                {fmtObjective(t.objective)}
              </td>
              {metricCols.map((col) =>
                (["full", "is", "oos"] as const).map((side) => {
                  const key = `${col.key}::${side}`;
                  const v = metricValue(t, col.key, side);
                  const tone = v === null ? "text-slate-500" : side === "is" ? "text-slate-400" : side === "full" ? "text-slate-300" : "text-slate-200";
                  return (
                    <td
                      key={key}
                      className={`${cell} ${tone} ${side === "oos" ? "" : "border-l border-slate-800/60"}`}
                      style={shade(key, idx)}
                    >
                      {fmtValue(v, col.format)}
                    </td>
                  );
                }),
              )}
            </tr>
          ))}
          {paddingBottom > 0 && (
            <tr aria-hidden="true">
              <td colSpan={totalCols} style={{ height: paddingBottom, padding: 0, border: 0 }} />
            </tr>
          )}
        </tbody>
      </table>
      {bestRunId && (
        <p className="text-micro text-slate-500 mt-1">Best run: {bestRunId}</p>
      )}
    </div>
  );
}
