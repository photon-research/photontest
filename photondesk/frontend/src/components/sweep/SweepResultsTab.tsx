import { useEffect, useMemo, useState, useCallback } from "react";
import { useSweepStore } from "@/stores/sweepStore";
import SweepHeader from "./SweepHeader";
import SweepResultsTable, { sweepColumns } from "./SweepResultsTable";
import SweepSensitivityChart from "./SweepSensitivityChart";
import { tableMatrix, tableXlsxSheet } from "@/components/common/DataTable";
import { downloadCsv } from "@/utils/csv";
import { downloadXlsx } from "@/utils/xlsx";
import { useMetricRegistry } from "@/utils/metricRegistry";
import { sortSweepRuns } from "@/utils/sweepSort";
import { errorText } from "@/components/live/liveFormat";
import type { SweepSpec } from "@/types/sweep";

interface Props {
  sessionId: string;
  sweepId: string;
  onOpenCompare?: (runIds: string[]) => void;
  onNavigateToRun?: (runId: string) => void;
}

export default function SweepResultsTab({ sessionId, sweepId, onOpenCompare, onNavigateToRun }: Props) {
  const detail = useSweepStore((s) => s.sweepDetails[sweepId]);
  const fetchDetail = useSweepStore((s) => s.fetchSweepDetail);
  const registry = useMetricRegistry();
  const [sortBy, setSortBy] = useState("Sharpe");
  const [sortAscending, setSortAscending] = useState(false);
  const [selectedRunIds, setSelectedRunIds] = useState<Set<string>>(new Set());
  // Once detail loads, seed the table sort to the sweep's objective (sort_by /
  // direction) so the backend-chosen best run sits at the top. Keyed on sweepId
  // so it runs once per sweep and never fights the user's later sort toggles.
  const [sortSeeded, setSortSeeded] = useState<string | null>(null);

  const [loadError, setLoadError] = useState<string | null>(null);
  const load = useCallback(async () => {
    setLoadError(null);
    try {
      await fetchDetail(sessionId, sweepId);
    } catch (e) {
      setLoadError(errorText(e));
    }
  }, [sessionId, sweepId, fetchDetail]);

  useEffect(() => {
    void load();
  }, [load]);

  const paramPaths = useMemo(() => {
    if (!detail) return [];
    const spec = detail.sweep.sweep_spec as unknown as SweepSpec;
    return spec?.params?.map((p: { path: string }) => p.path) ?? [];
  }, [detail]);

  // The metric the sweep optimized for (sort_by) drives the sensitivity view,
  // independent of the table's local sort toggle.
  const objectiveMetric = useMemo(() => {
    if (!detail) return "Sharpe";
    const spec = detail.sweep.sweep_spec as unknown as SweepSpec;
    return spec?.sort_by ?? "Sharpe";
  }, [detail]);

  useEffect(() => {
    if (!detail || sortSeeded === sweepId) return;
    const spec = detail.sweep.sweep_spec as unknown as SweepSpec;
    setSortBy(spec?.sort_by ?? "Sharpe");
    setSortAscending(spec?.sort_ascending ?? false);
    setSortSeeded(sweepId);
  }, [detail, sweepId, sortSeeded]);

  const handleSortChange = useCallback((metric: string) => {
    if (metric === sortBy) {
      setSortAscending((prev) => !prev);
    } else {
      setSortBy(metric);
      setSortAscending(false);
    }
  }, [sortBy]);

  // The runs in the same order the table displays them, so Compare-Top-N, the
  // selection-aware compare, AND the CSV export all honor the active sort.
  const sortedRuns = useMemo(() => {
    if (!detail) return [];
    return sortSweepRuns(detail.runs, sortBy, sortAscending);
  }, [detail, sortBy, sortAscending]);

  // The CSV holds the table's columns and text in the table's order (active
  // sort), so CSV row N is the table's row N.
  const handleExportCsv = useCallback(() => {
    if (!detail) return;
    const [headers, ...rows] = tableMatrix(sweepColumns(paramPaths, registry, sortedRuns), sortedRuns);
    downloadCsv(`sweep-${sweepId}.csv`, headers, rows);
  }, [detail, paramPaths, registry, sweepId, sortedRuns]);

  const handleExportXlsx = useCallback(() => {
    if (!detail) return;
    downloadXlsx(`sweep-${sweepId}.xlsx`, [tableXlsxSheet("Sweep", sweepColumns(paramPaths, registry, sortedRuns), sortedRuns)]);
  }, [detail, paramPaths, registry, sweepId, sortedRuns]);

  // X11: Compare respects the table's checkbox selection. With rows checked it
  // compares THOSE runs (in display order); otherwise it falls back to the top 5.
  const compareIds = useMemo(() => {
    if (selectedRunIds.size > 0) {
      return sortedRuns.filter((r) => selectedRunIds.has(r.run_id)).map((r) => r.run_id);
    }
    return sortedRuns.slice(0, 5).map((r) => r.run_id);
  }, [sortedRuns, selectedRunIds]);

  const handleCompareTopN = useCallback(() => {
    if (!detail || !onOpenCompare || compareIds.length === 0) return;
    onOpenCompare(compareIds);
  }, [detail, onOpenCompare, compareIds]);

  const handleToggleSelect = useCallback((runId: string) => {
    setSelectedRunIds((prev) => {
      const next = new Set(prev);
      if (next.has(runId)) next.delete(runId);
      else next.add(runId);
      return next;
    });
  }, []);

  if (!detail) {
    if (loadError) {
      return (
        <div className="h-full flex flex-col items-center justify-center gap-2 text-sm">
          <div className="text-red-400">Could not load sweep results: {loadError}</div>
          <button
            onClick={() => { void load(); }}
            className="px-2.5 py-0.5 text-mini rounded border border-slate-600 text-slate-300 hover:bg-slate-800 cursor-pointer"
          >
            Retry
          </button>
        </div>
      );
    }
    return (
      <div className="h-full flex items-center justify-center text-slate-500 text-sm">
        Loading sweep results...
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col bg-slate-950">
      <SweepHeader
        status={detail.sweep.status}
        completedRuns={detail.sweep.completed_runs}
        totalRuns={detail.sweep.total_runs}
        failedRuns={detail.sweep.failed_runs}
        sortBy={sortBy}
        onSortChange={handleSortChange}
        onExportCsv={handleExportCsv}
        onExportXlsx={handleExportXlsx}
        onCompareTopN={handleCompareTopN}
        selectedCount={selectedRunIds.size}
      />
      <SweepSensitivityChart
        runs={detail.runs}
        paramPaths={paramPaths}
        metric={objectiveMetric}
      />
      <div className="flex-1 min-h-0 overflow-auto">
        <SweepResultsTable
          runs={detail.runs}
          paramPaths={paramPaths}
          sortBy={sortBy}
          sortAscending={sortAscending}
          onSortChange={handleSortChange}
          onRowClick={onNavigateToRun}
          selectedRunIds={selectedRunIds}
          onToggleSelect={handleToggleSelect}
        />
      </div>
    </div>
  );
}
