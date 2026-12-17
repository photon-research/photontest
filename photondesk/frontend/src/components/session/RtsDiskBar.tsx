// "Changed on disk" bar of an RTS script: the file is no longer the one this
// session read. Keep mine (write the editor text), Load theirs (replace the
// editor text, undoable) or Compare (line diff, mine → the file).

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import LineDiffView from "@/components/common/LineDiffView";
import type { RtsLineDiff } from "@/types/rts";

interface Props {
  missing: boolean;
  onKeepMine: () => void;
  onLoadTheirs: () => void;
  onCompare: () => Promise<RtsLineDiff>;
}

const button = "rounded border border-amber-600/70 px-2 py-0.5 hover:bg-amber-500/20 cursor-pointer";

export default function RtsDiskBar({ missing, onKeepMine, onLoadTheirs, onCompare }: Props) {
  const [diff, setDiff] = useState<RtsLineDiff | null>(null);
  const [comparing, setComparing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!diff) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setDiff(null); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [diff]);

  const compare = async () => {
    setComparing(true);
    setError(null);
    try {
      setDiff(await onCompare());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not compare");
    } finally {
      setComparing(false);
    }
  };

  return (
    <>
      <div role="alert" data-testid="rts-disk-bar" className="flex flex-wrap items-center gap-2 px-3 py-1 border-b border-amber-600/60 bg-amber-500/15 text-mini text-amber-300">
        <span className="font-medium">
          {missing
            ? "This file is no longer on disk."
            : "This file changed on disk since you opened it."}
        </span>
        <span className="text-slate-400">Your edits are not saved to it yet.</span>
        {error && <span className="text-negative">{error}</span>}
        <span className="flex-1" />
        <button type="button" className={button} onClick={onKeepMine} title="Write your version over the file">
          Keep mine
        </button>
        {!missing && (
          <>
            <button type="button" className={button} onClick={onLoadTheirs} title="Replace your version with the file (Ctrl+Z undoes)">
              Load theirs
            </button>
            <button type="button" className={button} onClick={() => void compare()} disabled={comparing}>
              {comparing ? "Comparing…" : "Compare"}
            </button>
          </>
        )}
      </div>
      {diff && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={() => setDiff(null)}>
          <div
            role="dialog"
            aria-modal="true"
            aria-label="Your version and the file on disk"
            data-testid="rts-disk-compare"
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[85vh] w-[900px] max-w-[95vw] flex-col rounded-lg border border-slate-700 bg-slate-900 shadow-xl"
          >
            <header className="flex items-center gap-2 border-b border-slate-800 px-4 py-2">
              <h3 className="text-cozy font-semibold text-slate-200">Your version → the file on disk</h3>
              <span className="font-mono text-mini">
                <span className="text-emerald-400">+{diff.added}</span> <span className="text-red-400">−{diff.removed}</span>
              </span>
              <button type="button" onClick={() => setDiff(null)} aria-label="Close" className="ml-auto text-slate-500 hover:text-slate-200 cursor-pointer">
                <X size={14} />
              </button>
            </header>
            <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3">
              <p className="mb-2 text-mini text-slate-400">
                <span className="text-negative">−</span> lines only in your version, <span className="text-positive">+</span> lines only in the file.
              </p>
              {diff.lines.length === 0 ? (
                <p className="text-mini text-slate-500">Same text.</p>
              ) : (
                <LineDiffView lines={diff.lines} />
              )}
            </div>
            <footer className="flex items-center gap-2 border-t border-slate-800 px-4 py-2 text-mini">
              <button type="button" className="rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:border-slate-500 hover:text-white cursor-pointer" onClick={() => { setDiff(null); onKeepMine(); }}>
                Keep mine
              </button>
              <button type="button" className="rounded border border-slate-700 px-2 py-0.5 text-slate-300 hover:border-slate-500 hover:text-white cursor-pointer" onClick={() => { setDiff(null); onLoadTheirs(); }}>
                Load theirs
              </button>
              <span className="ml-auto text-slate-500">Esc closes</span>
            </footer>
          </div>
        </div>
      )}
    </>
  );
}
