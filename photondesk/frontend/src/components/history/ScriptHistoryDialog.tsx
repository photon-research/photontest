// Script history of an RTS session's file: every version newest first (who
// changed it, its latest Test, tags and a note), compare two versions, and
// restore an old one as a new version. History is never rewritten.

import { useEffect, useState } from "react";
import { History, X } from "lucide-react";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { useScriptHistoryStore } from "@/stores/scriptHistoryStore";
import { relativeTime } from "@/utils/relativeTime";
import type { ScriptVersion, VersionCompare } from "@/types/scriptHistory";
import VersionCompareView from "./VersionCompareView";
import { runSummary } from "./runSummary";

interface Props {
  sessionId: string;
  open: boolean;
  /** The editor has text not saved to the file. */
  dirty: boolean;
  onClose: () => void;
  /** The file now holds a restored version: load it into the editor. */
  onRestored: () => Promise<void> | void;
  /** Show a run in the results below the editor. */
  onOpenRun?: (runId: string) => void;
}

const EDITOR_STYLE: Record<string, string> = {
  desk: "border-sky-700 text-sky-300",
  agent: "border-violet-700 text-violet-300",
  "outside edit": "border-amber-700 text-amber-300",
};

const button = "rounded border border-slate-700 px-2 py-0.5 text-mini text-slate-300 hover:bg-slate-800 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed";

function MetaEditor({ version, onSave, onCancel }: {
  version: ScriptVersion;
  onSave: (tags: string[], note: string) => void;
  onCancel: () => void;
}) {
  const [tags, setTags] = useState(version.tags.join(", "));
  const [note, setNote] = useState(version.note);
  return (
    <div className="mt-1 flex flex-wrap items-center gap-2">
      <input
        aria-label="Tags"
        value={tags}
        onChange={(e) => setTags(e.target.value)}
        placeholder="tags, comma separated"
        className="w-40 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-mini text-slate-200"
      />
      <input
        aria-label="Note"
        value={note}
        onChange={(e) => setNote(e.target.value)}
        placeholder="note"
        className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-mini text-slate-200"
      />
      <button type="button" className={button} onClick={() => onSave(tags.split(",").map((t) => t.trim()).filter(Boolean), note)}>
        Save
      </button>
      <button type="button" className={button} onClick={onCancel}>Cancel</button>
    </div>
  );
}

export default function ScriptHistoryDialog({ sessionId, open, dirty, onClose, onRestored, onOpenRun }: Props) {
  const history = useScriptHistoryStore((s) => s.bySession[sessionId]);
  const loading = useScriptHistoryStore((s) => !!s.loading[sessionId]);
  const loadError = useScriptHistoryStore((s) => s.error[sessionId] ?? null);
  const [selected, setSelected] = useState<string[]>([]);
  const [compare, setCompare] = useState<VersionCompare | null>(null);
  const [editing, setEditing] = useState<string | null>(null);
  const [restoring, setRestoring] = useState<ScriptVersion | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    setCompare(null);
    setSelected([]);
    setError(null);
    void useScriptHistoryStore.getState().load(sessionId);
  }, [open, sessionId]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape" || restoring) return;
      if (compare) setCompare(null);
      else onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, compare, restoring, onClose]);

  if (!open) return null;
  const versions = history?.versions ?? [];
  const byCommit = new Map(versions.map((v) => [v.commit, v]));

  const toggle = (commit: string) =>
    setSelected((cur) => (cur.includes(commit) ? cur.filter((c) => c !== commit) : [...cur, commit].slice(-2)));

  const pair = selected.map((c) => byCommit.get(c)).filter((v): v is ScriptVersion => !!v)
    .sort((x, y) => x.number - y.number);

  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    try {
      await action();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const openCompare = () => run(async () => {
    setCompare(await useScriptHistoryStore.getState().compare(sessionId, pair[0].commit, pair[1].commit));
  });

  const confirmRestore = () => {
    const version = restoring;
    setRestoring(null);
    if (!version) return;
    void run(async () => {
      await useScriptHistoryStore.getState().restore(sessionId, version.commit);
      await onRestored();
    });
  };

  return (
    <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/60" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Script history"
        data-testid="script-history"
        className="flex h-[85vh] w-[min(64rem,calc(100vw-2rem))] flex-col rounded-lg border border-slate-700 bg-slate-900 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="flex items-center gap-2 border-b border-slate-800 px-3 py-2">
          <History size={14} className="text-slate-400" />
          <h3 className="text-cozy font-semibold text-slate-200">Script history</h3>
          <span className="truncate text-mini text-slate-500" title={history?.path}>{history?.path}</span>
          <span className="flex-1" />
          {compare ? (
            <button type="button" className={button} onClick={() => setCompare(null)}>Back to versions</button>
          ) : (
            <button
              type="button"
              className={button}
              disabled={pair.length !== 2 || busy}
              onClick={() => { void openCompare(); }}
              data-testid="history-compare"
              title="Tick two versions to compare them"
            >
              {pair.length === 2 ? `Compare v${pair[0].number} → v${pair[1].number}` : "Compare"}
            </button>
          )}
          <button type="button" aria-label="Close" onClick={onClose} className="text-slate-500 hover:text-slate-200 cursor-pointer">
            <X size={16} />
          </button>
        </header>
        {(error || loadError) && (
          <div role="alert" className="border-b border-red-900 bg-red-950/40 px-3 py-1 text-mini text-red-300">{error || loadError}</div>
        )}
        <div className="min-h-0 flex-1 overflow-y-auto px-3 py-2">
          {compare ? (
            <VersionCompareView compare={compare} />
          ) : loading && !history ? (
            <div className="text-mini text-slate-500">Loading versions…</div>
          ) : versions.length === 0 ? (
            <div className="text-mini text-slate-500">No versions yet. Saving the script records the first one.</div>
          ) : (
            <ul className="flex flex-col divide-y divide-slate-800" data-testid="history-versions">
              {versions.map((v, i) => {
                const latestEdit = v.edited_run && (!v.run || (v.edited_run.finished_at ?? "") > (v.run.finished_at ?? ""))
                  ? v.edited_run : null;
                return (
                  <li key={v.commit} className="py-1.5" data-testid="history-version" data-number={v.number}>
                    <div className="flex flex-wrap items-center gap-2 text-mini">
                      <input
                        type="checkbox"
                        aria-label={`Compare version ${v.number}`}
                        checked={selected.includes(v.commit)}
                        onChange={() => toggle(v.commit)}
                        className="accent-indigo-500"
                      />
                      <span className="font-semibold text-slate-100">v{v.number}</span>
                      <span className={`rounded border px-1 text-micro ${EDITOR_STYLE[v.editor] ?? "border-slate-700 text-slate-400"}`}>{v.editor}</span>
                      {i === 0 && <span className="text-micro text-emerald-400">current</span>}
                      <span className="text-slate-500" title={v.created_at}>{relativeTime(v.created_at)}</span>
                      {v.detail && <span className="text-slate-400">{v.detail}</span>}
                      {v.tags.map((t) => (
                        <span key={t} className="rounded bg-indigo-900/60 px-1.5 text-micro text-indigo-200">{t}</span>
                      ))}
                      {v.note && <span className="truncate text-slate-300" title={v.note}>“{v.note}”</span>}
                      <span className="flex-1" />
                      <button type="button" className={button} onClick={() => setEditing(editing === v.commit ? null : v.commit)}>
                        Tag / note
                      </button>
                      {i > 0 && (
                        <button type="button" className={button} disabled={busy} onClick={() => setRestoring(v)} data-testid="history-restore">
                          Restore
                        </button>
                      )}
                    </div>
                    <div className="ml-6 mt-0.5 flex flex-col gap-0.5 text-mini">
                      {v.run ? (
                        <button
                          type="button"
                          className="w-fit text-left text-slate-300 hover:text-white cursor-pointer"
                          onClick={() => onOpenRun?.(v.run!.id)}
                          data-testid="history-run"
                        >
                          Run #{v.run.run_number}: {runSummary(v.run)}
                        </button>
                      ) : (
                        <span className="text-slate-500">Not tested</span>
                      )}
                      {latestEdit && (
                        <button
                          type="button"
                          className="w-fit text-left text-slate-500 hover:text-slate-300 cursor-pointer"
                          onClick={() => onOpenRun?.(latestEdit.id)}
                          data-testid="history-edited-run"
                        >
                          Run #{latestEdit.run_number}, unsaved edit of version {v.number}: {runSummary(latestEdit)}
                        </button>
                      )}
                    </div>
                    {editing === v.commit && (
                      <div className="ml-6">
                        <MetaEditor
                          version={v}
                          onCancel={() => setEditing(null)}
                          onSave={(tags, note) => {
                            setEditing(null);
                            void run(() => useScriptHistoryStore.getState().setMeta(sessionId, v.commit, tags, note));
                          }}
                        />
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      </div>
      <div onClick={(e) => e.stopPropagation()}>
        <ConfirmDialog
          open={!!restoring}
          title={`Restore version ${restoring?.number ?? ""}?`}
          message={`The file gets version ${restoring?.number ?? ""}'s text as a new version${versions.length ? ` (v${versions[0].number + 1})` : ""}. No version is deleted.${dirty ? " Your unsaved edits in the editor are replaced (Ctrl+Z in the editor undoes)." : ""}`}
          confirmLabel="Restore"
          onConfirm={confirmRestore}
          onCancel={() => setRestoring(null)}
        />
      </div>
    </div>
  );
}
