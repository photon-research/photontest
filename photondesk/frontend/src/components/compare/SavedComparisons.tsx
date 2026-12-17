// Named comparisons: save the workbench (selection and view) under a name and
// restore it later. A portfolio's Runs tab lists that portfolio's comparisons;
// the global Compare tab lists every one.

import { useEffect, useRef, useState } from "react";
import { Pencil, Save, Trash2 } from "lucide-react";
import { getScope, useCompareStore } from "@/stores/compareStore";
import { useSavedComparesStore } from "@/stores/savedComparesStore";
import { scopeSessionId, useResultsViewStore } from "@/stores/resultsViewStore";

interface Props {
  scope: string;
  /** Set in a portfolio's Runs tab: save there and list only its comparisons. */
  sessionId?: string | null;
}

export default function SavedComparisons({ scope, sessionId = null }: Props) {
  const sets = useSavedComparesStore((s) => s.sets);
  const load = useSavedComparesStore((s) => s.load);
  const selection = useCompareStore((s) => getScope(s, scope).runs);
  const [naming, setNaming] = useState(false);
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  // Enter saves and unmounts the input; its blur must not save a second time.
  const renamingRef = useRef<string | null>(null);
  renamingRef.current = renamingId;

  useEffect(() => {
    load().catch(() => setError("Saved comparisons could not be loaded"));
  }, [load]);

  const shown = sessionId ? sets.filter((s) => s.session_id === sessionId) : sets;

  const save = async () => {
    const state = useCompareStore.getState().captureComparison(scope);
    try {
      const saved = await useSavedComparesStore.getState().saveSet(name, state, sessionId);
      if (saved) setActiveId(saved.id);
      setNaming(false);
      setName("");
      setError(null);
    } catch {
      setError("Could not save the comparison");
    }
  };

  const restore = (id: string) => {
    const saved = sets.find((s) => s.id === id);
    if (!saved) return;
    useCompareStore.getState().applyComparison(scope, saved.state);
    // A portfolio's restored comparison brings its baseline back as the pinned one.
    const portfolio = scopeSessionId(scope);
    if (portfolio) {
      const restored = getScope(useCompareStore.getState(), scope).baselineRunId;
      void useResultsViewStore.getState().setBaseline(portfolio, restored).catch(() => {});
    }
    setActiveId(id);
  };

  const rename = async (id: string, next: string) => {
    if (renamingRef.current !== id) return;
    renamingRef.current = null;
    setRenamingId(null);
    const saved = sets.find((s) => s.id === id);
    if (!saved || !next.trim() || next.trim() === saved.name) return;
    try {
      await useSavedComparesStore.getState().renameSet(id, next);
      setError(null);
    } catch {
      setError("Could not rename the comparison");
    }
  };

  const remove = async (id: string) => {
    try {
      await useSavedComparesStore.getState().removeSet(id);
      if (activeId === id) setActiveId(null);
    } catch {
      setError("Could not delete the comparison");
    }
  };

  return (
    <section aria-label="Saved comparisons" data-testid="saved-comparisons">
      <div className="flex items-center justify-between px-3 pt-3 pb-0.5">
        <h4 className="text-micro font-semibold uppercase tracking-wider text-slate-500">Saved comparisons</h4>
        <button
          type="button"
          disabled={selection.length === 0}
          onClick={() => setNaming((v) => !v)}
          title="Save the selected runs and this view under a name"
          className="inline-flex items-center gap-1 text-mini text-slate-400 hover:text-white disabled:text-slate-700 cursor-pointer disabled:cursor-default"
        >
          <Save size={10} aria-hidden="true" /> Save current
        </button>
      </div>
      {naming && (
        <form
          className="flex items-center gap-1 px-3 py-1"
          onSubmit={(e) => { e.preventDefault(); void save(); }}
        >
          <input
            autoFocus
            aria-label="Comparison name"
            value={name}
            maxLength={120}
            onChange={(e) => setName(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Escape") setNaming(false); }}
            placeholder="Name"
            className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-tiny text-slate-200 placeholder:text-slate-500 focus:border-indigo-500/70 focus:outline-none"
          />
          <button type="submit" disabled={!name.trim()} className="rounded bg-indigo-600 px-1.5 py-0.5 text-mini text-white disabled:opacity-40 cursor-pointer">
            Save
          </button>
        </form>
      )}
      {error && <div className="px-3 text-mini text-red-400">{error}</div>}
      <ul className="px-1.5 pb-2">
        {shown.length === 0 && <li className="px-2 text-mini text-slate-500">None yet</li>}
        {shown.map((saved) => (
          <li key={saved.id} className="group flex items-center">
            {renamingId === saved.id ? (
              <input
                autoFocus
                aria-label={`New name for ${saved.name}`}
                defaultValue={saved.name}
                maxLength={120}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void rename(saved.id, e.currentTarget.value);
                  if (e.key === "Escape") setRenamingId(null);
                }}
                onBlur={(e) => void rename(saved.id, e.currentTarget.value)}
                className="min-w-0 flex-1 rounded border border-indigo-500/60 bg-slate-950 px-1.5 py-0.5 text-tiny text-slate-100 focus:outline-none"
              />
            ) : (
            <button
              type="button"
              onClick={() => restore(saved.id)}
              onKeyDown={(e) => { if (e.key === "F2") { e.preventDefault(); setRenamingId(saved.id); } }}
              aria-label={`Load saved comparison ${saved.name}`}
              aria-current={activeId === saved.id ? "true" : undefined}
              title={`${saved.state.runs.length} runs${saved.state.baselineRunId ? " · baseline set" : ""}${saved.state.period ? ` · ${saved.state.period}` : ""}`}
              className={`flex min-w-0 flex-1 items-center justify-between rounded px-2 py-1 text-left text-tiny cursor-pointer ${
                activeId === saved.id ? "bg-slate-800 text-slate-100" : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
              }`}
            >
              <span className="truncate">{saved.name}</span>
              <span className="ml-2 font-mono text-mini text-slate-500">{saved.state.runs.length}</span>
            </button>
            )}
            <button
              type="button"
              onClick={() => setRenamingId(saved.id)}
              aria-label={`Rename saved comparison ${saved.name}`}
              title="Rename"
              className="px-1 text-slate-500 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-slate-200 cursor-pointer"
            >
              <Pencil size={11} aria-hidden="true" />
            </button>
            <button
              type="button"
              onClick={() => void remove(saved.id)}
              aria-label={`Delete saved comparison ${saved.name}`}
              className="px-1 text-slate-700 opacity-0 group-hover:opacity-100 focus:opacity-100 hover:text-red-400 cursor-pointer"
            >
              <Trash2 size={11} aria-hidden="true" />
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
