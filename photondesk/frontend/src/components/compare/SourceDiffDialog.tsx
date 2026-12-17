// What changed between two runs: the settings that differ and a line diff of
// the scripts. Opened from the workbench "Changed" column and the run history.

import { useEffect, useState } from "react";
import { X } from "lucide-react";
import LineDiffView from "@/components/common/LineDiffView";
import { getRunSourceDiff } from "@/api/runHistory";
import { restoreVersion, useRunHistoryStore } from "@/stores/runHistoryStore";
import type { RunSource, RunSourceDiff } from "@/types/runHistory";

function short(value: unknown): string {
  if (value === null || value === undefined) return "—";
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.length > 60 ? `${text.slice(0, 59)}…` : text;
}

function runTitle(run: RunSource): string {
  return `#${run.run_number}${run.label ? ` ${run.label}` : ""}`;
}

function KindNote({ run }: { run: RunSource }) {
  if (run.source_kind !== "generated") return null;
  return (
    <span className="ml-1 rounded bg-slate-800 px-1 text-micro text-slate-400" title="This run's script was written from its settings: the editor text did not match them, or the run predates kept scripts.">
      written from settings
    </span>
  );
}

export default function SourceDiffDialog() {
  const request = useRunHistoryStore((s) => s.diff);
  const close = useRunHistoryStore((s) => s.closeDiff);
  const [diff, setDiff] = useState<RunSourceDiff | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [restoring, setRestoring] = useState(false);

  useEffect(() => {
    if (!request) return;
    let cancelled = false;
    setDiff(null);
    setError(null);
    getRunSourceDiff(request.a, request.b)
      .then((d) => { if (!cancelled) setDiff(d); })
      .catch((e: Error) => { if (!cancelled) setError(e.message || "Could not load the scripts"); });
    return () => { cancelled = true; };
  }, [request]);

  useEffect(() => {
    if (!request) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") close(); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [request, close]);

  if (!request) return null;

  const openInEditor = (run: RunSource) => {
    useRunHistoryStore.getState().viewSource({ sessionId: run.session_id, runId: run.run_id });
    close();
  };

  const restore = async (run: RunSource) => {
    setRestoring(true);
    try {
      await restoreVersion({ sessionId: run.session_id, runId: run.run_id });
      close();
    } catch {
      setError("Could not restore this version");
    } finally {
      setRestoring(false);
    }
  };

  const button = "rounded border border-slate-700 px-2 py-0.5 text-mini text-slate-300 hover:border-slate-500 hover:text-white cursor-pointer disabled:opacity-40";

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={close}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Script changes between runs"
        data-testid="source-diff-dialog"
        onClick={(e) => e.stopPropagation()}
        className="flex max-h-[85vh] w-[900px] max-w-[95vw] flex-col rounded-lg border border-slate-700 bg-slate-900 shadow-xl"
      >
        <header className="flex items-center gap-2 border-b border-slate-800 px-4 py-2">
          <h3 className="text-cozy font-semibold text-slate-200">
            {diff ? (
              <>
                What changed: {runTitle(diff.a)}<KindNote run={diff.a} /> → {runTitle(diff.b)}<KindNote run={diff.b} />
              </>
            ) : "What changed"}
          </h3>
          {diff && (
            <span className="font-mono text-mini">
              <span className="text-emerald-400">+{diff.added}</span> <span className="text-red-400">−{diff.removed}</span>
            </span>
          )}
          <button type="button" onClick={close} aria-label="Close" className="ml-auto text-slate-500 hover:text-slate-200 cursor-pointer">
            <X size={14} />
          </button>
        </header>

        {error && <div className="px-4 py-2 text-mini text-red-400">{error}</div>}
        {!diff && !error && <div className="px-4 py-6 text-tiny text-slate-500">Loading…</div>}

        {diff && (
          <div className="min-h-0 flex-1 overflow-y-auto px-4 py-3 space-y-3">
            {diff.a.session_id !== diff.b.session_id && (
              <p className="text-mini text-amber-300">These runs belong to different portfolios.</p>
            )}
            <section aria-label="Settings that differ">
              <h4 className="mb-1 text-micro font-semibold uppercase tracking-wider text-slate-500">Settings</h4>
              {diff.config_changes.length === 0 ? (
                <p className="text-mini text-slate-500">Same settings.</p>
              ) : (
                <table className="w-full text-mini">
                  <tbody>
                    {diff.config_changes.map((change) => (
                      <tr key={change.key} className="border-b border-slate-800/60">
                        <td className="py-0.5 pr-3 font-mono text-slate-300">{change.key}</td>
                        <td className="py-0.5 pr-3 font-mono text-red-300">{short(change.run_a)}</td>
                        <td className="py-0.5 font-mono text-emerald-300">{short(change.run_b)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </section>
            <section aria-label="Script diff">
              <h4 className="mb-1 text-micro font-semibold uppercase tracking-wider text-slate-500">Script</h4>
              {diff.lines.length === 0 ? (
                <p className="text-mini text-slate-500">Same script.</p>
              ) : (
                <LineDiffView lines={diff.lines} />
              )}
            </section>
          </div>
        )}

        {diff && (
          <footer className="flex items-center gap-2 border-t border-slate-800 px-4 py-2">
            <button type="button" className={button} onClick={() => openInEditor(diff.a)}>
              Open {runTitle(diff.a)} in editor
            </button>
            <button type="button" className={button} disabled={restoring} onClick={() => void restore(diff.a)}>
              Restore {runTitle(diff.a)}
            </button>
            <span className="ml-auto text-mini text-slate-500">Esc closes</span>
          </footer>
        )}
      </div>
    </div>
  );
}
