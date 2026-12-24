// Toolbar of an authored-RTS session: the script runs as written, as a Test
// (the main button), an Optimize, a Scan or tomorrow's Orders. Each saves the text first.
// A script opened from a file also shows whether the file is saved (Ctrl+S).
// What is used now and then (history, run on save, engine options) is behind "...".

import { useRef, useState, type ReactNode } from "react";
import { Ellipsis, History, PanelLeftClose, PanelLeftOpen, Play, Save } from "lucide-react";
import { useClickOutside } from "@/hooks/useClickOutside";
import SourceStatusBadge from "./SourceStatusBadge";
import type { RtsRunKind } from "@/types/run";
import type { RtsSaveState } from "./useRtsFile";
import EngineOptionsPopover from "./EngineOptionsPopover";

const TEST_TITLE = "Run the script's strategies (RealTest Test). Ctrl+Enter";
const OTHER_RUNS: { kind: RtsRunKind; label: string; title: string }[] = [
  { kind: "rts_optimize", label: "Optimize", title: "Run the script's Optimize settings (RealTest Optimize)" },
  { kind: "rts_scan", label: "Scan", title: "Run the script's Scan section (RealTest Scan)" },
  { kind: "rts_orders", label: "Orders", title: "Write tomorrow's order list and basket (RealTest Orders)" },
];

const REPORTS = [
  { view: "robustness", label: "Robustness", title: "Questions about the newest Test" },
  { view: "signal", label: "Signal", title: "What prices did after a formula of the script" },
] as const;

export const SAVE_STATE: Record<RtsSaveState, { label: string; style: string; title: string }> = {
  saved: { label: "Saved", style: "bg-emerald-800 text-white", title: "The file on disk matches the editor" },
  unsaved: { label: "Unsaved", style: "bg-slate-700 text-slate-100", title: "Ctrl+S saves to the file" },
  saving: { label: "Saving…", style: "bg-sky-800 text-white", title: "Writing the file" },
  failed: { label: "Save failed", style: "bg-red-800 text-white", title: "The file could not be written" },
  changed: { label: "Changed on disk", style: "bg-amber-700 text-white", title: "Someone else changed the file" },
};

interface Props {
  /** The script's name, in front of its path. */
  title?: ReactNode;
  originPath?: string | null;
  saving: boolean;
  running: boolean;
  onRun: (kind: RtsRunKind) => void;
  /** Open a report of the script's newest Test; null while there is none. */
  onReport: ((view: "robustness" | "signal") => void) | null;
  /** The script has a Scan section. */
  hasScan: boolean;
  /** The script has a SetupScore or an EntrySetup. */
  hasSignal: boolean;
  onToggleFocus?: () => void;
  /** What the toggle shows next. */
  toggleLabel?: string;
  /** Set for a script opened from a file: the file's save state. */
  fileSaveState?: RtsSaveState;
  fileSaveError?: string | null;
  /** "cp1252" when the file is Windows-ANSI. */
  encoding?: string | null;
  onSave?: () => void;
  runOnSave?: boolean;
  onRunOnSaveChange?: (on: boolean) => void;
  /** Open the file's script history (versions, compare, restore). */
  onHistory?: () => void;
  engineOptions?: Record<string, unknown>;
  onEngineOptionChange?: (key: string, value: unknown) => void;
  /** The script names no data and no default data is set: runs wait for it. */
  needsData?: boolean;
  /** Paper trade the tested script; `paperWaits` says what is missing first. */
  onPaper?: () => void;
  paperWaits?: string | null;
  /** Open the default-data setting. */
  onSetData?: () => void;
}

const BUTTON = "px-2 py-1 text-tiny font-medium rounded border border-slate-700 bg-slate-800 text-slate-300 hover:text-white cursor-pointer disabled:cursor-not-allowed disabled:text-slate-500";

export default function RtsToolbar({
  title, originPath, saving, running, onRun, onReport, hasScan, hasSignal, onToggleFocus, toggleLabel = "Hide editor",
  fileSaveState, fileSaveError, encoding, onSave, runOnSave = false, onRunOnSaveChange,
  onHistory,
  engineOptions, onEngineOptionChange, needsData = false, onSetData, onPaper, paperWaits,
}: Props) {
  const state = fileSaveState ? SAVE_STATE[fileSaveState] : null;
  const [more, setMore] = useState(false);
  const moreRef = useRef<HTMLDivElement>(null);
  useClickOutside(moreRef, () => setMore(false));
  return (
    <div className="flex flex-wrap items-center gap-2 px-3 py-1 border-b border-slate-700 bg-slate-900/50">
      {title}
      <span className="text-mini text-slate-500 truncate min-w-0 max-w-32 flex-1" title={originPath ?? undefined}>{originPath}</span>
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
      {onToggleFocus && (
        <button
          type="button"
          onClick={onToggleFocus}
          title={`${toggleLabel} (Ctrl+E)`}
          className="px-2 py-0.5 text-mini font-medium rounded cursor-pointer inline-flex items-center gap-1 whitespace-nowrap bg-slate-800 text-slate-400 hover:text-slate-200 border border-slate-700"
        >
          {toggleLabel === "Hide editor" ? <PanelLeftClose size={11} /> : <PanelLeftOpen size={11} />}
          {toggleLabel}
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
      {OTHER_RUNS.filter(({ kind }) => hasScan || kind !== "rts_scan").map(({ kind, label, title }) => (
        <button
          key={kind}
          type="button"
          onClick={() => onRun(kind)}
          disabled={running || needsData}
          title={needsData ? "Set default data or add an Import / DataFile first" : title}
          data-testid={`rts-run-${kind.slice(4)}`}
          className={BUTTON}
        >
          {label}
        </button>
      ))}
      {onPaper && (
        <button
          type="button"
          onClick={onPaper}
          disabled={running || !!paperWaits}
          title={paperWaits ?? "Prepare this tested script for a paper account. Nothing trades until you start it."}
          data-testid="rts-paper"
          className={BUTTON}
        >
          Paper trade this
        </button>
      )}
      {REPORTS.filter(({ view }) => hasSignal || view !== "signal").map(({ view, label, title }) => (
        <button key={view} type="button" onClick={() => onReport?.(view)} disabled={!onReport} data-testid={`rts-${view}`} className={BUTTON} title={onReport ? title : "Run a Test first"}>
          {label}
        </button>
      ))}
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
      <div ref={moreRef} className="relative" onKeyDown={(e) => { if (e.key === "Escape") setMore(false); }}>
        <button type="button" onClick={() => setMore((v) => !v)} aria-expanded={more} aria-label="More" title="History, run on save, engine options" data-testid="rts-more" className={BUTTON}>
          <Ellipsis size={14} aria-hidden="true" />
        </button>
        {more && (
          <div className="absolute right-0 top-full z-50 mt-1 flex w-max flex-col items-start gap-2 rounded border border-slate-700 bg-slate-900 p-3 text-mini text-slate-300 shadow-xl">
            {onHistory && (
              <button type="button" onClick={() => { setMore(false); onHistory(); }} title="Every saved version of this file: compare, restore, tag" data-testid="rts-history"
                className="inline-flex items-center gap-1 cursor-pointer hover:text-white">
                <History size={11} aria-hidden="true" />
                History
              </button>
            )}
            {onRunOnSaveChange && (
              <label className="inline-flex items-center gap-1 cursor-pointer select-none" title="Run a Test each time the file is saved">
                <input type="checkbox" checked={runOnSave} onChange={(e) => onRunOnSaveChange(e.target.checked)} data-testid="rts-run-on-save" className="accent-indigo-500" />
                Run on save
              </label>
            )}
            {engineOptions && onEngineOptionChange && (
              <div className="flex items-center gap-2">
                Engine options <EngineOptionsPopover engineOptions={engineOptions} onChange={onEngineOptionChange} />
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
