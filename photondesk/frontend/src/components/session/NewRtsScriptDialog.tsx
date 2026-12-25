// New RTS script: pick one of your library folders (or the ready default
// scripts folder, made on first use) and a file name; the file is written from
// the template and opens as a session that saves back to it.

import { useCallback, useEffect, useState } from "react";
import { getDefaultData } from "@/api/settings";
import { useRtsScriptStore } from "@/stores/rtsScriptStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { NEW_RTS_EVENT, READY_SCRIPTS, RTS_TEMPLATE, rtsTemplateFor, rtsTemplateForYahoo, scriptNameFor, type NewRtsRequest } from "@/templates/rtsTemplate";
import type { LibraryRoot } from "@/types/library";

const input = "w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-tiny text-slate-200 focus:border-indigo-500 focus:outline-none";

export default function NewRtsScriptDialog() {
  const [open, setOpen] = useState(false);
  const [roots, setRoots] = useState<LibraryRoot[] | null>(null);
  const [rootId, setRootId] = useState("");
  // The default scripts folder, offered when the user has no folder of their own.
  const [defaultPath, setDefaultPath] = useState<string | null>(null);
  const [name, setName] = useState("new_strategy.rts");
  const [dataFile, setDataFile] = useState<string | null>(null);
  const [symbols, setSymbols] = useState<string[] | null>(null);
  // One of READY_SCRIPTS by its file name; "" is the template. Not offered for prices chosen on the Data page.
  const [ready, setReady] = useState<string | null>("");
  const [folder, setFolder] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const loadRoots = useCallback(async (select?: string) => {
    const store = useRtsScriptStore.getState();
    const all = await store.libraryRoots();
    const own = all.filter((r) => !r.builtin && r.accessible);
    setRoots(own);
    setRootId((current) => select ?? (own.some((r) => r.id === current) ? current : own[0]?.id ?? ""));
    if (own.length === 0) {
      setDefaultPath((await store.defaultRoot()).path);
    }
  }, []);

  useEffect(() => {
    const onOpen = (e: Event) => {
      const request = (e as CustomEvent<NewRtsRequest | undefined>).detail ?? {};
      setOpen(true);
      setError(null);
      setRoots(null);
      setDefaultPath(null);
      setDataFile(request.dataFile ?? null);
      setSymbols(request.symbols ?? null);
      setReady(request.dataFile || request.symbols ? null : "");
      setName(request.name ? scriptNameFor(request.name) : "new_strategy.rts");
      loadRoots().catch(() => setError("Could not list your library folders"));
      // Without default data a script needs prices of its own to run at once: SPY, which the quickstart has saved.
      if (!request.dataFile && !request.symbols) {
        getDefaultData().then((data) => { if (!data.effective && !data.error) setSymbols(["SPY"]); }).catch(() => {});
      }
    };
    window.addEventListener(NEW_RTS_EVENT, onOpen);
    return () => window.removeEventListener(NEW_RTS_EVENT, onOpen);
  }, [loadRoots]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);

  if (!open) return null;

  const message = (e: unknown) => {
    const text = e instanceof Error ? e.message : String(e);
    const detail = /"detail":\s*"([^"]+)"/.exec(text);
    return detail ? detail[1] : text;
  };

  const addFolder = async () => {
    if (!folder.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const root = await useRtsScriptStore.getState().addLibraryRoot(folder.trim());
      await loadRoots(root.id);
      setFolder("");
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  const useDefaultFolder = roots !== null && roots.length === 0 && defaultPath !== null;

  const create = async () => {
    if ((!rootId && !useDefaultFolder) || !name.trim()) return;
    setBusy(true);
    setError(null);
    try {
      const store = useRtsScriptStore.getState();
      const target = rootId || (await store.createDefaultRoot()).id;
      const workspaceId = useWorkspaceStore.getState().activeIndex;
      const text = READY_SCRIPTS.find((script) => script.name === ready)?.text ?? (symbols ? rtsTemplateForYahoo(symbols) : dataFile ? rtsTemplateFor(dataFile) : RTS_TEMPLATE);
      const session = await store.createScriptSession(target, name.trim(), text, workspaceId);
      setOpen(false);
      window.dispatchEvent(new CustomEvent("photondesk:open-session", {
        detail: { sessionId: session.id, name: session.name ?? name },
      }));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60" onClick={() => setOpen(false)}>
      <div
        role="dialog"
        aria-modal="true"
        aria-label="New RTS script"
        data-testid="new-rts-dialog"
        onClick={(e) => e.stopPropagation()}
        className="w-[420px] max-w-[95vw] rounded-lg border border-slate-700 bg-slate-800 p-4 shadow-xl"
      >
        <h3 className="mb-1 text-cozy font-semibold text-slate-200">New RTS script</h3>
        <p className="mb-3 text-mini text-slate-400">
          A new .rts file in one of your library folders.
        </p>
        {ready !== null && (
          <fieldset className="mb-2 space-y-1 text-mini text-slate-400">
            <legend>Start from</legend>
            {[{ name: "", says: "A simple trend template" }, ...READY_SCRIPTS].map((script) => (
              <label key={script.name} className="flex items-start gap-1.5 cursor-pointer">
                <input type="radio" name="start-from" className="mt-0.5" checked={ready === script.name}
                  onChange={() => { setReady(script.name); setName(script.name || "new_strategy.rts"); }} />
                {script.says}
              </label>
            ))}
          </fieldset>
        )}
        {!ready && (dataFile || symbols) && (
          <p className="mb-2 text-mini text-slate-400 break-all" data-testid="new-rts-data-file">
            Data: <span className="font-mono text-slate-300">{symbols ? `Yahoo daily prices of ${symbols.join(", ")}` : dataFile}</span>
          </p>
        )}
        {roots === null ? (
          <p className="text-mini text-slate-500">Loading folders…</p>
        ) : (
          <div className="mb-3 space-y-2">
            {roots.length === 0 ? (
              <p className="text-mini text-slate-400" data-testid="new-rts-default-folder">
                Saved in <span className="font-mono text-slate-300">{defaultPath ?? "…"}</span>
                {" "}(made now; it shows in the Library as Scripts).
              </p>
            ) : (
              <label className="block text-mini text-slate-400">
                Folder
                <select className={`${input} mt-0.5`} value={rootId} onChange={(e) => setRootId(e.target.value)}>
                  {roots.map((r) => <option key={r.id} value={r.id}>{r.label} ({r.path})</option>)}
                </select>
              </label>
            )}
            <label className="block text-mini text-slate-400">
              File name
              <input
                className={`${input} mt-0.5`}
                value={name}
                autoFocus
                onChange={(e) => setName(e.target.value)}
                onKeyDown={(e) => { if (e.key === "Enter") void create(); }}
              />
            </label>
            {roots.length === 0 && (
              <details className="text-mini text-slate-500">
                <summary className="cursor-pointer">Use another folder</summary>
                <div className="mt-1 flex gap-1.5">
                  <input
                    className={input}
                    placeholder="/home/you/scripts"
                    value={folder}
                    onChange={(e) => setFolder(e.target.value)}
                    onKeyDown={(e) => { if (e.key === "Enter") void addFolder(); }}
                    aria-label="Folder path"
                  />
                  <button type="button" disabled={busy} onClick={() => void addFolder()} className="rounded bg-slate-700 px-2 text-tiny text-slate-200 hover:bg-slate-600 cursor-pointer">
                    Add
                  </button>
                </div>
              </details>
            )}
          </div>
        )}
        {error && <p className="mb-2 text-mini text-red-400">{error}</p>}
        <div className="flex justify-end gap-2">
          <button type="button" onClick={() => setOpen(false)} className="px-3 py-1 text-tiny text-slate-400 hover:text-slate-200 cursor-pointer">Cancel</button>
          <button
            type="button"
            disabled={busy || (!rootId && !useDefaultFolder) || !name.trim()}
            onClick={() => void create()}
            className="rounded bg-indigo-500 px-3 py-1 text-tiny text-white hover:bg-indigo-400 cursor-pointer disabled:opacity-50 disabled:cursor-default"
          >
            Create
          </button>
        </div>
      </div>
    </div>
  );
}
