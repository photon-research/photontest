import { useEffect, useRef, useState } from "react";
import { useRunQueueStore } from "@/stores/runQueueStore";
import { useClickOutside } from "@/hooks/useClickOutside";

export default function RunQueueIndicator() {
  const activeRuns = useRunQueueStore((s) => s.activeRuns);
  const startPolling = useRunQueueStore((s) => s.startPolling);
  const stopPolling = useRunQueueStore((s) => s.stopPolling);
  const [showDropdown, setShowDropdown] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    startPolling();
    return () => stopPolling();
  }, [startPolling, stopPolling]);

  useClickOutside(rootRef, () => setShowDropdown(false));
  useEffect(() => {
    if (!showDropdown) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") setShowDropdown(false);
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [showDropdown]);

  if (activeRuns.length === 0) return null;

  return (
    <div className="relative" ref={rootRef}>
      <button
        onClick={() => setShowDropdown((v) => !v)}
        title="Active runs"
        className="flex items-center gap-1 px-2 py-0.5 rounded text-mini bg-indigo-600/30 text-indigo-300 border border-indigo-500/30 cursor-pointer"
      >
        <span className="w-1.5 h-1.5 rounded-full bg-indigo-400 animate-pulse" />
        <span>{activeRuns.length}</span>
      </button>
      {showDropdown && (
        <div className="absolute top-full right-0 mt-1 w-48 bg-slate-900 border border-slate-700 rounded shadow-lg z-50">
          {activeRuns.map((r) => (
            <div key={r.id} className="px-3 py-1.5 text-mini border-b border-slate-800 last:border-0">
              <div className="text-slate-300">Run #{r.run_number}</div>
              <div className="text-slate-500">{r.session_id?.slice(0, 6)} · {r.status}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
