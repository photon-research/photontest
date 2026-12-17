import { useState } from "react";
import { ChevronDown, ChevronRight, PanelTopClose, PanelTopOpen, Undo2, Play } from "lucide-react";
import DataSourcePicker from "./DataSourcePicker";
import EngineOptionsPopover from "./EngineOptionsPopover";
import SourceStatusBadge from "./SourceStatusBadge";

export type EditorMode = "guided" | "source";
// "rts" (authored RealTest) has its own toolbar and never switches format.
export type SourceViewMode = "pts" | "json" | "rts";

interface Props {
  mode: EditorMode;
  onModeChange: (mode: EditorMode) => void;
  sourceFormat?: SourceViewMode;
  onSourceFormatChange?: (fmt: SourceViewMode) => void;
  sourceSyncStatus?: "synced" | "saving" | "invalid" | "saved";
  dataSource: string;
  startDate: string;
  endDate: string;
  benchmarkSource: string;
  initialCapital: number;
  engineOptions: Record<string, unknown>;
  /** Shows the Python-only `dtype` engine option. */
  hasPythonStrategy?: boolean;
  onFieldChange: (field: string, value: string | number) => void;
  onEngineOptionChange: (key: string, value: unknown) => void;
  /**
   * Apply a data source plus any preset-owned engine_options (e.g. a flexdata
   * universe). When omitted, the picker falls back to `onFieldChange`.
   */
  onDataSourceChange?: (dataSource: string, engineOptions?: Record<string, unknown>) => void;
  onRun: () => void;
  /** X25: one-click signal probe (entry-signal match-rate before a full run). */
  onProbe?: () => void;
  probing?: boolean;
  /** L13: export the current config as a runnable standalone .py script. */
  onExportCode?: () => void;
  exportingCode?: boolean;
  onRevertToLastRun?: () => void;
  running: boolean;
  runDisabled?: boolean;
  /** No data source yet: Run waits for one and the data picker is highlighted. */
  needsDataSource?: boolean;
  onToggleReference: () => void;
  referenceVisible: boolean;
  onToggleSweep: () => void;
  sweepVisible: boolean;
  onToggleOptimize: () => void;
  optimizeVisible: boolean;
  /**
   * X24: toggle the editor "focus" mode — collapse the editor zone so the
   * results get full height. Omit to hide the control entirely.
   */
  onToggleFocus?: () => void;
  /** X24: whether the editor zone is currently collapsed (focus mode on). */
  editorCollapsed?: boolean;
}

export default function EditorToolbar({
  mode,
  onModeChange,
  sourceFormat = "pts",
  onSourceFormatChange,
  sourceSyncStatus,
  dataSource,
  startDate,
  endDate,
  benchmarkSource,
  initialCapital,
  engineOptions,
  hasPythonStrategy,
  onFieldChange,
  onEngineOptionChange,
  onDataSourceChange,
  onRun,
  onProbe,
  probing,
  onExportCode,
  exportingCode,
  onRevertToLastRun,
  running,
  runDisabled,
  needsDataSource = false,
  onToggleReference,
  referenceVisible,
  onToggleSweep,
  sweepVisible,
  onToggleOptimize,
  optimizeVisible,
  onToggleFocus,
  editorCollapsed = false,
}: Props) {
  const [configExpanded, setConfigExpanded] = useState(true);

  return (
    <div className="border-b border-slate-700 bg-slate-900/50">
      {/* Row 1: Mode + actions */}
      <div className="flex items-center gap-2 px-3 py-1">
        <div className="flex rounded overflow-hidden border border-slate-700">
          <button
            onClick={() => onModeChange("guided")}
            className={`px-2 py-0.5 text-mini font-medium cursor-pointer ${
              mode === "guided" ? "bg-indigo-500 text-white" : "bg-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            Guided
          </button>
          <button
            onClick={() => onModeChange("source")}
            className={`px-2 py-0.5 text-mini font-medium cursor-pointer ${
              mode === "source" ? "bg-indigo-500 text-white" : "bg-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            Source
          </button>
        </div>

        {mode === "source" && onSourceFormatChange && (
          <div className="flex rounded overflow-hidden border border-slate-700">
            <button
              onClick={() => onSourceFormatChange("pts")}
              className={`px-2 py-0.5 text-mini font-medium cursor-pointer ${
                sourceFormat === "pts" ? "bg-black text-white" : "bg-slate-800 text-slate-500 hover:text-slate-300"
              }`}
              title="PhotonTest Script text"
            >
              PTS
            </button>
            <button
              onClick={() => onSourceFormatChange("json")}
              className={`px-2 py-0.5 text-mini font-medium cursor-pointer ${
                sourceFormat === "json" ? "bg-black text-white" : "bg-slate-800 text-slate-500 hover:text-slate-300"
              }`}
            >
              JSON
            </button>
          </div>
        )}

        {sourceSyncStatus && <SourceStatusBadge status={sourceSyncStatus} />}

        <button
          onClick={onToggleReference}
          className={`px-2 py-0.5 text-mini font-medium rounded cursor-pointer ${
            referenceVisible
              ? "bg-indigo-600 text-white"
              : "bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
          }`}
          title="Expression reference: every function and field"
        >
          Reference
        </button>

        <button
          onClick={onToggleSweep}
          className={`px-2 py-0.5 text-mini font-medium rounded cursor-pointer ${
            sweepVisible
              ? "bg-indigo-600 text-white"
              : "bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
          }`}
        >
          Sweep
        </button>

        <button
          onClick={onToggleOptimize}
          className={`px-2 py-0.5 text-mini font-medium rounded cursor-pointer ${
            optimizeVisible
              ? "bg-indigo-600 text-white"
              : "bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
          }`}
        >
          Optimize
        </button>

        <button
          onClick={() => setConfigExpanded((v) => !v)}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer inline-flex items-center gap-1"
          title={configExpanded ? "Hide config" : "Show config"}
          aria-expanded={configExpanded}
        >
          {configExpanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
          Config
        </button>

        {onToggleFocus && (
          <button
            onClick={onToggleFocus}
            aria-pressed={editorCollapsed}
            title={editorCollapsed ? "Show the editor (Ctrl+E)" : "Hide the editor so results fill the tab (Ctrl+E)"}
            className={`px-2 py-0.5 text-mini font-medium rounded cursor-pointer inline-flex items-center gap-1 ${
              editorCollapsed
                ? "bg-indigo-600 text-white"
                : "bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
            }`}
          >
            {editorCollapsed ? <PanelTopOpen size={11} /> : <PanelTopClose size={11} />}
            {editorCollapsed ? "Show editor" : "Hide editor"}
          </button>
        )}

        <div className="flex-1" />
        {onRevertToLastRun && (
          <button
            type="button"
            onClick={onRevertToLastRun}
            className="px-2 py-0.5 text-mini font-medium rounded border border-amber-700 text-amber-300 hover:bg-amber-700/30 cursor-pointer inline-flex items-center gap-1"
            title="Revert to the config used in the last successful run"
          >
            <Undo2 size={11} />
            Revert
          </button>
        )}
        {onExportCode && (
          <button
            type="button"
            onClick={onExportCode}
            disabled={exportingCode}
            title="Export a runnable standalone Python script for this strategy"
            className="px-2 py-1 text-tiny font-medium rounded cursor-pointer border border-slate-600 bg-slate-800 text-slate-300 hover:text-white hover:border-slate-500 disabled:opacity-50 disabled:cursor-wait"
          >
            {exportingCode ? "Exporting..." : "Export Code"}
          </button>
        )}
        {onProbe && (
          <button
            type="button"
            onClick={onProbe}
            disabled={probing || running || runDisabled}
            title="Count how often the entry condition fires, before a full backtest"
            className={`px-2 py-1 text-tiny font-medium rounded cursor-pointer border ${
              probing || running || runDisabled
                ? "border-slate-700 bg-slate-700 text-slate-500 cursor-not-allowed"
                : "border-slate-600 bg-slate-800 text-slate-300 hover:text-white hover:border-slate-500"
            }`}
          >
            {probing ? "Counting..." : "Count signals"}
          </button>
        )}
        <button
          onClick={onRun}
          disabled={running || runDisabled}
          title={needsDataSource ? "Pick a data source first" : undefined}
          data-testid="run-backtest"
          className={`px-3 py-1 text-tiny font-medium rounded cursor-pointer inline-flex items-center gap-1 ${
            running || runDisabled
              ? "bg-slate-700 text-slate-500 cursor-not-allowed"
              : "bg-green-700 text-white hover:bg-green-600"
          }`}
        >
          {!running && <Play size={11} />}
          {running ? "Running..." : "Run"}
        </button>
      </div>

      {/* Row 2: Config fields (collapsible) */}
      {(configExpanded || needsDataSource) && (
        <div className="flex items-center gap-2 px-3 py-1 border-t border-slate-800/50 flex-wrap">
          <div
            data-testid="data-source-field"
            data-needs-data={needsDataSource ? "true" : "false"}
            className={`flex items-center gap-1.5 ${needsDataSource ? "rounded ring-2 ring-amber-400/80 px-1" : ""}`}
          >
            <DataSourcePicker
              value={dataSource}
              engineOptions={engineOptions}
              onChange={(path, opts) => {
                if (onDataSourceChange) onDataSourceChange(path, opts);
                else onFieldChange("dataSource", path);
              }}
            />
            {needsDataSource && (
              <span className="text-mini text-amber-300" role="status">Pick data to run</span>
            )}
          </div>
          <input
            type="text"
            aria-label="Start date"
            value={startDate}
            onChange={(e) => onFieldChange("startDate", e.target.value)}
            placeholder="Start date"
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-24"
          />
          <span className="text-mini text-slate-500">to</span>
          <input
            type="text"
            aria-label="End date"
            value={endDate}
            onChange={(e) => onFieldChange("endDate", e.target.value)}
            placeholder="End date"
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-24"
          />
          <input
            type="text"
            aria-label="Benchmark data source"
            value={benchmarkSource}
            onChange={(e) => onFieldChange("benchmarkSource", e.target.value)}
            placeholder="benchmark (yfinance:SPY)"
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-32"
          />
          <input
            type="number"
            aria-label="Initial capital"
            value={initialCapital}
            onChange={(e) => onFieldChange("initialCapital", Number(e.target.value))}
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-24"
          />
          <EngineOptionsPopover engineOptions={engineOptions} onChange={onEngineOptionChange} hasPythonStrategy={hasPythonStrategy} />
        </div>
      )}
    </div>
  );
}
