import { useState, useEffect, useRef } from "react";
import { liveTradingEnabled } from "@/constants/featureFlags";

export type SidebarMode = "sessions" | "data" | "settings" | "library";

interface Props {
  activeMode: SidebarMode;
  onModeChange: (mode: SidebarMode) => void;
  activeWorkspace: number;
  onWorkspaceChange: (index: number) => void;
  workspaceNames: string[];
  onRenameWorkspace: (index: number, name: string) => void;
  onOpenLive?: () => void;
  /** The Live page is in front: the menu marks it. */
  liveOpen?: boolean;
  onOpenRecentRuns?: () => void;
}

const MODE_ICONS: Record<SidebarMode, React.ReactNode> = {
  sessions: (
    <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
      <path d="M2 2h12v2H2V2zm0 4h12v2H2V6zm0 4h8v2H2v-2z" />
    </svg>
  ),
  library: (
    <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
      <path d="M1 1h5v5H1V1zm0 7h5v5H1V8zm7-7h5v5H8V1zm0 7h5v5H8V8z" opacity=".15" />
      <path d="M1.5 1h4v5h-4V1zm0 7h4v5h-4V8zm7-7h4v5h-4V1zm0 7h4v5h-4V8z" fill="none" stroke="currentColor" strokeWidth="1" />
    </svg>
  ),
  data: (
    <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
      <path d="M1 14V2h2v10h2V6h2v6h2V4h2v8h2V8h2v6H1z" />
    </svg>
  ),
  settings: (
    <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
      <path d="M8 10a2 2 0 100-4 2 2 0 000 4zm6.32-1.906l-1.098-.635a5.527 5.527 0 000-2.918l1.098-.635a.5.5 0 00.183-.683l-1-1.732a.5.5 0 00-.683-.183l-1.098.634a5.482 5.482 0 00-2.528-1.46V.5a.5.5 0 00-.5-.5h-2a.5.5 0 00-.5.5v1.082a5.482 5.482 0 00-2.528 1.46L2.568 2.41a.5.5 0 00-.683.183l-1 1.732a.5.5 0 00.183.683l1.098.635a5.527 5.527 0 000 2.918l-1.098.635a.5.5 0 00-.183.683l1 1.732a.5.5 0 00.683.183l1.098-.634a5.482 5.482 0 002.528 1.46V15.5a.5.5 0 00.5.5h2a.5.5 0 00.5-.5v-1.082a5.482 5.482 0 002.528-1.46l1.098.634a.5.5 0 00.683-.183l1-1.732a.5.5 0 00-.183-.683z" />
    </svg>
  ),
};

const MODES: { mode: SidebarMode; title: string }[] = [
  { mode: "sessions", title: "Scripts" },
  { mode: "library", title: "Library" },
  { mode: "data", title: "Data" },
  { mode: "settings", title: "Settings" },
];

export default function ActivityBar({
  activeMode,
  onModeChange,
  activeWorkspace,
  onWorkspaceChange,
  workspaceNames,
  onRenameWorkspace,
  onOpenLive,
  liveOpen = false,
  onOpenRecentRuns,
}: Props) {
  const [renamingIndex, setRenamingIndex] = useState<number | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [explainerOpen, setExplainerOpen] = useState(false);
  const explainerRef = useRef<HTMLDivElement>(null);

  // Close explainer on Escape (mirrors EngineOptionsPopover)
  useEffect(() => {
    if (!explainerOpen) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") setExplainerOpen(false);
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [explainerOpen]);

  // Close explainer on outside click
  useEffect(() => {
    if (!explainerOpen) return;
    const handler = (e: MouseEvent) => {
      if (explainerRef.current && !explainerRef.current.contains(e.target as Node)) {
        setExplainerOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [explainerOpen]);

  const startRename = (i: number) => {
    setRenamingIndex(i);
    setRenameValue(workspaceNames[i] ?? `Workspace ${i + 1}`);
  };

  const commitRename = (i: number) => {
    const trimmed = renameValue.trim();
    if (trimmed) {
      onRenameWorkspace(i, trimmed);
    }
    setRenamingIndex(null);
  };

  const cancelRename = () => {
    setRenamingIndex(null);
  };

  return (
    <div className="w-14 min-w-14 bg-slate-900 border-r border-slate-700 flex flex-col items-center pt-2 gap-2">
      {MODES.map(({ mode, title }) => (
        <button
          key={mode}
          title={title}
          onClick={() => onModeChange(mode)}
          className={`w-12 rounded flex flex-col items-center justify-center gap-0.5 py-1 cursor-pointer transition-colors ${
            activeMode === mode && !liveOpen
              ? "bg-indigo-500 text-white"
              : "text-slate-500 hover:text-slate-300 hover:bg-slate-800"
          }`}
        >
          {MODE_ICONS[mode]}
          <span className="text-micro leading-none">{title}</span>
        </button>
      ))}
      <button
        title="Compare runs"
        onClick={onOpenRecentRuns}
        className="w-12 rounded flex flex-col items-center justify-center gap-0.5 py-1 cursor-pointer text-slate-500 hover:text-slate-300 hover:bg-slate-800"
      >
        <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
          <path d="M8 1a7 7 0 100 14A7 7 0 008 1zM7.5 4h1v4.2l3 1.8-.5.86L7.5 8.7V4z" />
        </svg>
        <span className="text-micro leading-none">Compare</span>
      </button>
      {/* Shown only when the shell knows a live daemon answers (it passes onOpenLive then). */}
      {liveTradingEnabled() && onOpenLive && (
        <button
          title="Live Trading"
          onClick={onOpenLive}
          className={`w-12 rounded flex flex-col items-center justify-center gap-0.5 py-1 cursor-pointer ${
            liveOpen ? "bg-indigo-500 text-white" : "text-slate-500 hover:text-slate-300 hover:bg-slate-800"}`}
        >
          <svg viewBox="0 0 16 16" fill="currentColor" className="w-4 h-4">
            <path d="M8.5 1L3 9h4.5v6L13 7H8.5V1z" />
          </svg>
          <span className="text-micro leading-none">Live</span>
        </button>
      )}
      <div className="flex-1" />
      <div className="flex flex-col gap-1 pb-3 items-center" ref={explainerRef}>
        {/* Label above its help button: side by side they are wider than the
            bar, and the shell clips the overflow ("ORKSPACES"). */}
        <div className="relative flex flex-col items-center gap-0.5">
          <span className="text-nano uppercase tracking-tighter whitespace-nowrap text-slate-500 leading-none">
            Workspaces
          </span>
          <button
            type="button"
            aria-label="About workspaces"
            title="What are workspaces?"
            onClick={() => setExplainerOpen((o) => !o)}
            className="w-3.5 h-3.5 rounded-full flex items-center justify-center text-nano leading-none text-slate-500 hover:text-slate-200 hover:bg-slate-800 cursor-pointer"
          >
            <svg viewBox="0 0 16 16" fill="currentColor" className="w-2.5 h-2.5" aria-hidden="true">
              <path d="M8 1a7 7 0 100 14A7 7 0 008 1zM7.25 6.75h1.5v5h-1.5v-5zM8 3.75a.9.9 0 110 1.8.9.9 0 010-1.8z" />
            </svg>
          </button>
          {explainerOpen && (
            <div
              role="dialog"
              aria-label="About workspaces"
              className="absolute bottom-full left-0 mb-2 z-50 w-56 bg-slate-800 border border-slate-600 rounded-lg shadow-xl p-3 text-left"
            >
              <div className="text-tiny font-semibold text-slate-200 mb-1">Workspaces</div>
              <p className="text-mini text-slate-400 leading-snug">
                Each numbered button (1-4) is an independent layout. Switching keeps every
                workspace's open tabs and panels separate, so you can keep different research
                contexts side by side.
              </p>
              <p className="text-mini text-slate-400 leading-snug mt-1.5">
                <span className="text-slate-300">Double-click</span> a number to rename it.
              </p>
            </div>
          )}
        </div>
        {[0, 1, 2, 3].map((i) => {
          const name = workspaceNames[i] ?? `Workspace ${i + 1}`;
          if (renamingIndex === i) {
            return (
              <div key={i} className="relative">
                <button
                  type="button"
                  aria-label={name}
                  data-testid={`workspace-button-${i + 1}`}
                  title={name}
                  className={`w-[22px] h-[22px] rounded text-mini flex items-center justify-center cursor-pointer transition-colors ${
                    activeWorkspace === i
                      ? "bg-indigo-500 text-white"
                      : "bg-slate-800 text-slate-500 hover:text-slate-300"
                  }`}
                >
                  {i + 1}
                </button>
                <div className="absolute left-full ml-2 top-0 z-50 bg-slate-800 border border-slate-600 rounded shadow-lg p-1.5">
                  <input
                    autoFocus
                    value={renameValue}
                    onChange={(e) => setRenameValue(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") commitRename(i);
                      if (e.key === "Escape") cancelRename();
                    }}
                    onBlur={() => commitRename(i)}
                    placeholder="Workspace name"
                    className="w-32 bg-slate-900 rounded px-2 py-1 text-tiny text-slate-200 border border-slate-600 outline-none focus:border-indigo-500"
                  />
                </div>
              </div>
            );
          }
          return (
            <button
              key={i}
              aria-label={name}
              data-testid={`workspace-button-${i + 1}`}
              title={`${name} — double-click to rename`}
              onClick={() => onWorkspaceChange(i)}
              onDoubleClick={() => startRename(i)}
              className={`w-[22px] h-[22px] rounded text-mini flex items-center justify-center cursor-pointer transition-colors ${
                activeWorkspace === i
                  ? "bg-indigo-500 text-white"
                  : "bg-slate-800 text-slate-500 hover:text-slate-300"
              }`}
            >
              {i + 1}
            </button>
          );
        })}
      </div>
    </div>
  );
}
