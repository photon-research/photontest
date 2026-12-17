// Sweep results: the DataTable column model, look, "—" handling and polarity
// gradient, rendered by this component because it needs what DataTable does
// not offer: row virtualization, a sort controlled by the parent (shared with
// the header's sort menu, Compare Top N and CSV order), j/k/Enter navigation
// and a selection checkbox column.

import { useCallback, useEffect, useMemo, useRef } from "react";
import { ChevronUp, ChevronDown } from "lucide-react";
import { useVirtualizer } from "@tanstack/react-virtual";
import type { SweepRunResult } from "@/types/sweep";
import { gradientNorms, numFmtForUnit, type DataColumn } from "@/components/common/DataTable";
import { gradientBg } from "@/utils/gradient";
import { metricMeta, useMetricRegistry, type ResolvedRegistry } from "@/utils/metricRegistry";
import { sortSweepRuns } from "@/utils/sweepSort";
import { useTableKeyboardNav } from "@/hooks/useTableKeyboardNav";

interface Props {
  runs: SweepRunResult[];
  paramPaths: string[];
  sortBy: string;
  sortAscending: boolean;
  onSortChange: (metric: string) => void;
  onRowClick?: (runId: string) => void;
  selectedRunIds?: Set<string>;
  onToggleSelect?: (runId: string) => void;
}

/** Engine metrics shown for every sweep run (labels/formats from the registry). */
export const SWEEP_METRIC_KEYS = ["CAGR", "Sharpe", "MaxDD", "Trades", "PctWins", "ProfitFactor"];

/**
 * The sweep table columns, in display order: rank, parameters, metrics,
 * duration. Rank is the row's position in `sortedRuns` (the displayed order).
 * Used by the table and by the CSV export so both show the same text.
 */
export function sweepColumns(
  paramPaths: string[],
  registry: ResolvedRegistry,
  sortedRuns: SweepRunResult[],
): DataColumn<SweepRunResult>[] {
  const rank = new Map(sortedRuns.map((r, i) => [r.run_id, i + 1]));
  return [
    { key: "#", label: "#", align: "left", value: (r) => rank.get(r.run_id) ?? null, text: (r) => String(rank.get(r.run_id) ?? "") },
    ...paramPaths.map((path): DataColumn<SweepRunResult> => ({
      key: `param:${path}`,
      label: path.split(".").pop() ?? path,
      align: "left",
      text: (r) => String(r.params[path] ?? ""),
    })),
    ...SWEEP_METRIC_KEYS.map((key): DataColumn<SweepRunResult> => {
      const meta = metricMeta(registry, key);
      const pick = (r: SweepRunResult): number | null => {
        const v = r.metrics?.[key];
        return typeof v === "number" && !Number.isNaN(v) ? v : null;
      };
      return {
        key,
        label: meta.label,
        title: meta.description || undefined,
        value: pick,
        text: (r) => {
          const v = pick(r);
          return v === null ? "—" : v === Infinity ? "∞" : v === -Infinity ? "-∞" : meta.format(v);
        },
        polarity: meta.polarity,
        numFmt: numFmtForUnit(meta.unit),
      };
    }),
    {
      key: "duration",
      label: "Duration",
      value: (r) => (r.duration_ms ? r.duration_ms / 1000 : null),
      text: (r) => (r.duration_ms ? `${(r.duration_ms / 1000).toFixed(1)}s` : "—"),
      numFmt: '0.0"s"',
    },
  ];
}

export default function SweepResultsTable({
  runs, paramPaths, sortBy, sortAscending, onSortChange, onRowClick,
  selectedRunIds, onToggleSelect,
}: Props) {
  const registry = useMetricRegistry();
  const sortedRuns = useMemo(
    () => sortSweepRuns(runs, sortBy, sortAscending),
    [runs, sortBy, sortAscending],
  );
  const columns = useMemo(() => sweepColumns(paramPaths, registry, sortedRuns), [paramPaths, registry, sortedRuns]);
  // Gradient over ALL sorted rows (not just the rendered window).
  const norms = useMemo(
    () => new Map(columns.map((c) => [c.key, gradientNorms(sortedRuns, c)])),
    [columns, sortedRuns],
  );
  const sortable = new Set(SWEEP_METRIC_KEYS);

  // Virtualize rows so a large sweep result set (up to the 200-combo cap, and
  // robust beyond it) only renders a bounded window of <tr> to the DOM.
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const totalCols = (onToggleSelect ? 1 : 0) + columns.length;
  const rowVirtualizer = useVirtualizer({
    count: sortedRuns.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 24,
    overscan: 12,
  });
  const virtualRows = rowVirtualizer.getVirtualItems();
  const totalSize = rowVirtualizer.getTotalSize();
  const paddingTop = virtualRows.length > 0 ? virtualRows[0].start : 0;
  const paddingBottom =
    virtualRows.length > 0 ? totalSize - virtualRows[virtualRows.length - 1].end : 0;

  // X11: j/k/Enter keyboard navigation over the (sorted) rows. Enter opens the
  // active row; j/k move the cursor and scroll it into view through the
  // virtualizer (so off-screen rows still navigate correctly).
  const activate = useCallback(
    (i: number) => {
      const run = sortedRuns[i];
      if (run) onRowClick?.(run.run_id);
    },
    [sortedRuns, onRowClick],
  );
  const { activeIndex, setActiveIndex, handleKeyDown } = useTableKeyboardNav(
    sortedRuns.length,
    activate,
  );
  useEffect(() => {
    if (sortedRuns.length > 0) rowVirtualizer.scrollToIndex(activeIndex, { align: "auto" });
  }, [activeIndex, sortedRuns.length, rowVirtualizer]);

  return (
    <div
      ref={scrollRef}
      role="grid"
      tabIndex={0}
      aria-label="Sweep results"
      onKeyDown={handleKeyDown}
      className="h-full overflow-auto outline-none focus-visible:ring-1 focus-visible:ring-indigo-500/50"
    >
      <table className="w-full border-collapse text-tiny">
        <thead className="sticky top-0 z-10">
          <tr className="bg-slate-900 border-b border-slate-700">
            {onToggleSelect && <th scope="col" className="px-1 py-1.5 w-6"><span className="sr-only">Select</span></th>}
            {columns.map((col) => {
              const canSort = sortable.has(col.key);
              const active = canSort && sortBy === col.key;
              return (
                <th
                  key={col.key}
                  scope="col"
                  title={col.title}
                  aria-sort={active ? (sortAscending ? "ascending" : "descending") : canSort ? "none" : undefined}
                  onClick={canSort ? () => onSortChange(col.key) : undefined}
                  className={`px-2.5 py-1.5 font-semibold text-slate-300 whitespace-nowrap ${
                    col.align === "left" ? "text-left" : "text-right"
                  } ${canSort ? "cursor-pointer select-none hover:text-white" : ""}`}
                >
                  {col.label}
                  {active && (
                    <span className="ml-0.5 inline-flex items-center align-middle text-indigo-300" aria-hidden="true">
                      {sortAscending ? <ChevronUp size={11} /> : <ChevronDown size={11} />}
                    </span>
                  )}
                </th>
              );
            })}
          </tr>
        </thead>
        <tbody>
          {paddingTop > 0 && (
            <tr aria-hidden="true">
              <td colSpan={totalCols} style={{ height: paddingTop, padding: 0, border: 0 }} />
            </tr>
          )}
          {virtualRows.map((virtualRow) => {
            const idx = virtualRow.index;
            const run = sortedRuns[idx];
            const isActive = idx === activeIndex;
            return (
              <tr
                key={run.run_id}
                data-index={idx}
                data-row-key={run.run_id}
                aria-selected={isActive}
                ref={rowVirtualizer.measureElement}
                className={`border-b border-slate-800 cursor-pointer ${
                  isActive ? "outline outline-1 -outline-offset-1 outline-indigo-400/70 bg-indigo-500/5" : "hover:bg-slate-800/40"
                }`}
                onClick={() => { setActiveIndex(idx); onRowClick?.(run.run_id); }}
              >
                {onToggleSelect && (
                  <td className="px-1 py-1">
                    <input
                      type="checkbox"
                      aria-label={`Select run ${idx + 1}`}
                      checked={selectedRunIds?.has(run.run_id) ?? false}
                      onClick={(e) => e.stopPropagation()}
                      onChange={() => onToggleSelect(run.run_id)}
                      className="w-3 h-3"
                    />
                  </td>
                )}
                {columns.map((col) => {
                  const norm = norms.get(col.key)?.[idx] ?? null;
                  const missing = col.value ? col.value(run) === null : false;
                  const dim = col.key === "#" || col.key === "duration";
                  return (
                    <td
                      key={col.key}
                      className={`px-2.5 py-1 whitespace-nowrap ${col.align === "left" ? "text-left" : "text-right font-mono tabular-nums"} ${
                        missing || dim ? "text-slate-500" : "text-slate-200"
                      }`}
                      style={norm === null ? undefined : { backgroundColor: gradientBg(norm) }}
                    >
                      {col.text(run)}
                    </td>
                  );
                })}
              </tr>
            );
          })}
          {paddingBottom > 0 && (
            <tr aria-hidden="true">
              <td colSpan={totalCols} style={{ height: paddingBottom, padding: 0, border: 0 }} />
            </tr>
          )}
        </tbody>
      </table>
    </div>
  );
}
