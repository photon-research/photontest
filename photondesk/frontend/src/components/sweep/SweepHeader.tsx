import type { SweepStatus } from "@/types/sweep";
import { metricLabel } from "@/utils/metricFormat";

interface Props {
  status: SweepStatus;
  completedRuns: number;
  totalRuns: number;
  failedRuns: number;
  sortBy: string;
  onSortChange: (metric: string) => void;
  onExportCsv: () => void;
  onExportXlsx?: () => void;
  onCompareTopN: () => void;
  /** Number of rows checked in the results table. When > 0 the compare action
   *  targets the selection rather than the top-5. */
  selectedCount?: number;
}

const STATUS_COLORS: Record<SweepStatus, string> = {
  pending: "bg-yellow-800 text-yellow-200",
  running: "bg-blue-800 text-blue-200",
  completed: "bg-green-800 text-green-200",
  partial: "bg-orange-800 text-orange-200",
  failed: "bg-red-800 text-red-200",
  cancelled: "bg-slate-700 text-slate-300",
  interrupted: "bg-slate-700 text-slate-300",
};

const SORT_OPTIONS = ["Sharpe", "CAGR", "MaxDD", "Trades", "PctWins", "ProfitFactor"];

export default function SweepHeader({
  status, completedRuns, totalRuns, failedRuns,
  sortBy, onSortChange, onExportCsv, onExportXlsx, onCompareTopN, selectedCount = 0,
}: Props) {
  const compareLabel =
    selectedCount > 0 ? `Compare Selected (${selectedCount})` : "Compare Top 5";
  return (
    <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
      <span className={`px-1.5 py-0.5 rounded text-micro font-semibold ${STATUS_COLORS[status]}`}>
        {status.charAt(0).toUpperCase() + status.slice(1)}
      </span>
      <span className="text-mini text-slate-500">
        {completedRuns} of {totalRuns} runs completed
        {failedRuns > 0 && ` (${failedRuns} failed)`}
      </span>
      <div className="ml-auto flex items-center gap-1.5">
        <label className="text-micro text-slate-500">Sort:</label>
        <select aria-label="Sort metric" value={sortBy} onChange={(e) => onSortChange(e.target.value)}
          className="bg-slate-800 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300">
          {SORT_OPTIONS.map((m) => (<option key={m} value={m}>{metricLabel(m)}</option>))}
        </select>
        <button onClick={onCompareTopN}
          className="px-2 py-0.5 text-micro rounded border border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200 cursor-pointer">
          {compareLabel}</button>
        <button onClick={onExportCsv}
          className="px-2 py-0.5 text-micro rounded border border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200 cursor-pointer">
          Export CSV</button>
        {onExportXlsx && (
          <button type="button" onClick={onExportXlsx}
            className="px-2 py-0.5 text-micro rounded border border-slate-700 bg-slate-900 text-slate-400 hover:text-slate-200 cursor-pointer">
            Export XLSX</button>
        )}
      </div>
    </div>
  );
}
