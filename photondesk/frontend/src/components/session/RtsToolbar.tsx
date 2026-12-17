// Toolbar of an authored-RTS session: the script runs as written, as a Test
// (the main button), or from the "More" menu as an Optimize, a Scan or
// tomorrow's Orders. Each saves the text first.
// A script opened from a file also shows whether the file is saved (Ctrl+S).

import { History, PanelTopClose, PanelTopOpen, Play, Save } from "lucide-react";
import SourceStatusBadge from "./SourceStatusBadge";
import type { RtsRunKind } from "@/types/run";
import type { RunRecordOptions } from "@/api/runs";
import type { RtsSaveState } from "./useRtsFile";
import EngineOptionsPopover from "./EngineOptionsPopover";
import MenuButton from "@/components/common/MenuButton";

const TEST_TITLE = "Run the script's strategies (RealTest Test). Ctrl+Enter";
const MORE: { kind: RtsRunKind; label: string; title: string }[] = [
  { kind: "rts_optimize", label: "Optimize", title: "Run the script's Optimize settings (RealTest Optimize)" },
  { kind: "rts_scan", label: "Scan", title: "Run the script's Scan section (RealTest Scan)" },
  { kind: "rts_orders", label: "Orders", title: "Write tomorrow's order list and basket (RealTest Orders)" },
];

export const SAVE_STATE: Record<RtsSaveState, { label: string; style: string; title: string }> = {
  saved: { label: "Saved", style: "bg-emerald-800 text-white", title: "The file on disk matches the editor" },
  unsaved: { label: "Unsaved", style: "bg-slate-700 text-slate-100", title: "Ctrl+S saves to the file" },
  saving: { label: "Saving…", style: "bg-sky-800 text-white", title: "Writing the file" },
  failed: { label: "Save failed", style: "bg-red-800 text-white", title: "The file could not be written" },
  changed: { label: "Changed on disk", style: "bg-amber-700 text-white", title: "Someone else changed the file" },
};

interface Props {
  originPath?: string | null;
  saving: boolean;
  running: boolean;
  onRun: (kind: RtsRunKind) => void;
  onToggleFocus?: () => void;
  editorCollapsed?: boolean;
  /** Set for a script opened from a file: the file's save state. */
  fileSaveState?: RtsSaveState;
  fileSaveError?: string | null;
  /** "cp1252" when the file is Windows-ANSI. */
  encoding?: string | null;
  onSave?: () => void;
  runOnSave?: boolean;
  onRunOnSaveChange?: (on: boolean) => void;
  /** What the next Test also records (P&L breakdown, refused entries). */
  recordOptions?: RunRecordOptions;
  onRecordOptionsChange?: (options: RunRecordOptions) => void;
  /** Open the file's script history (versions, compare, restore). */
  onHistory?: () => void;
  engineOptions?: Record<string, unknown>;
  onEngineOptionChange?: (key: string, value: unknown) => void;
  /** The script names no data and no default data is set: runs wait for it. */
  needsData?: boolean;
  /** Open the default-data setting. */
  onSetData?: () => void;
}

const RECORD: { key: keyof RunRecordOptions; label: string; title: string; testId: string }[] = [
  {
    key: "include_pnl_attribution",
    label: "P&L breakdown",
    title: "The next Test also records P&L by long/short, StatsGroup and strategy (Breakdown tab). The run is slower.",
    testId: "rts-record-pnl",
  },
  {
    key: "include_refused_entries",
    label: "Refused entries",
    title: "The next Test also records the entries the caps refused (used by Alone and missed). The run is slower.",
    testId: "rts-record-refused",
  },
];

export default function RtsToolbar({
  originPath, saving, running, onRun, onToggleFocus, editorCollapsed = false,
  fileSaveState, fileSaveError, encoding, onSave, runOnSave = false, onRunOnSaveChange,
  recordOptions, onRecordOptionsChange, onHistory,
  engineOptions, onEngineOptionChange, needsData = false, onSetData,
}: Props) {
  const state = fileSaveState ? SAVE_STATE[fileSaveState] : null;
  return (
    <div className="flex items-center gap-2 px-3 py-1 border-b border-slate-700 bg-slate-900/50">
      <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-mini font-medium text-slate-300">RTS</span>
      <span className="text-mini text-slate-500 truncate min-w-0" title={originPath ?? undefined}>{originPath}</span>
      {encoding === "cp1252" && (
        <span className="text-micro text-slate-500 border border-slate-700 rounded px-1" title="The file is Windows-1252 (ANSI); it is saved the same way">
          ANSI
        </span>
      )}
      {state ? (
        <span
          className={`rounded px-1.5 py-0.5 text-mini font-medium whitespace-nowrap ${state.style}`}
          title={fileSaveState === "failed" && fileSaveError ? fileSaveError : state.title}
          data-testid="rts-save-state"
        >
          {state.label}
        </span>
      ) : (
        <SourceStatusBadge status={saving ? "saving" : "saved"} />
      )}
      {onSave && (
        <button
          type="button"
          onClick={onSave}
          disabled={fileSaveState === "saving"}
          title="Save to the file (Ctrl+S)"
          data-testid="rts-save"
          className="px-2 py-0.5 text-mini font-medium rounded cursor-pointer inline-flex items-center gap-1 bg-slate-800 text-slate-300 hover:text-white border border-slate-700 disabled:opacity-50"
        >
          <Save size={11} />
          Save
        </button>
      )}
      {onRunOnSaveChange && (
        <label className="inline-flex items-center gap-1 text-mini text-slate-400 cursor-pointer select-none" title="Run a Test each time the file is saved">
          <input
            type="checkbox"
            checked={runOnSave}
            onChange={(e) => onRunOnSaveChange(e.target.checked)}
            data-testid="rts-run-on-save"
            className="accent-indigo-500"
          />
          Run on save
        </label>
      )}
      {onRecordOptionsChange && RECORD.map(({ key, label, title, testId }) => (
        <label key={key} className="inline-flex items-center gap-1 text-mini text-slate-400 cursor-pointer select-none" title={title}>
          <input
            type="checkbox"
            checked={!!recordOptions?.[key]}
            onChange={(e) => onRecordOptionsChange({ ...recordOptions, [key]: e.target.checked })}
            data-testid={testId}
            className="accent-indigo-500"
          />
          {label}
        </label>
      ))}
      {onHistory && (
        <button
          type="button"
          onClick={onHistory}
          title="Every saved version of this file: compare, restore, tag"
          data-testid="rts-history"
          className="px-2 py-0.5 text-mini font-medium rounded cursor-pointer inline-flex items-center gap-1 bg-slate-800 text-slate-300 hover:text-white border border-slate-700"
        >
          <History size={11} />
          History
        </button>
      )}
      {engineOptions && onEngineOptionChange && (
        <EngineOptionsPopover engineOptions={engineOptions} onChange={onEngineOptionChange} />
      )}
      {onToggleFocus && (
        <button
          type="button"
          onClick={onToggleFocus}
          aria-pressed={editorCollapsed}
          className="px-2 py-0.5 text-mini font-medium rounded cursor-pointer inline-flex items-center gap-1 bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
        >
          {editorCollapsed ? <PanelTopOpen size={11} /> : <PanelTopClose size={11} />}
          {editorCollapsed ? "Show editor" : "Hide editor"}
        </button>
      )}
      <div className="flex-1" />
      {needsData && (
        <button
          type="button"
          onClick={onSetData}
          data-testid="rts-needs-data"
          title="The script has no Import and no DataFile, and no default data is set"
          className="px-2 py-1 text-mini font-medium rounded cursor-pointer border border-amber-500/70 bg-amber-900/30 text-amber-200 hover:bg-amber-900/50"
        >
          No data: set default data
        </button>
      )}
      <MenuButton
        label="More"
        title={needsData ? "Set default data or add an Import / DataFile first" : "Optimize, Scan or write tomorrow's Orders"}
        disabled={running || needsData}
        testId="rts-run-more"
        className="px-2 py-1 text-tiny font-medium rounded border border-slate-700 bg-slate-800 text-slate-300 hover:text-white cursor-pointer disabled:cursor-not-allowed disabled:text-slate-500"
        items={MORE.map(({ kind, label, title }) => ({ label, title, testId: `rts-run-${kind.slice(4)}`, onSelect: () => onRun(kind) }))}
      />
      <button
        type="button"
        onClick={() => onRun("rts_test")}
        disabled={running || needsData}
        title={needsData ? "Set default data or add an Import / DataFile first" : TEST_TITLE}
        data-testid="rts-run-test"
        className={`px-3 py-1 text-tiny font-medium rounded inline-flex items-center gap-1 ${
          running || needsData ? "bg-slate-700 text-slate-500 cursor-not-allowed" : "bg-green-700 text-white hover:bg-green-600 cursor-pointer"
        }`}
      >
        <Play size={11} />
        Test
      </button>
    </div>
  );
}
