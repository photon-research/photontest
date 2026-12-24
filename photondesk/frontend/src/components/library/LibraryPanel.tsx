import { useState, useEffect, useCallback, useRef } from "react";
import { RefreshCw } from "lucide-react";
import type { LibraryRoot, LibraryEntry } from "@/types/library";
import { listRoots, browseRoot, addRoot } from "@/api/library";
import { errorText, openLibraryFile } from "@/utils/libraryFiles";
import LibraryTree from "./LibraryTree";
import FilePreview from "./FilePreview";
import { SkeletonList, EmptyState } from "@/components/common/Loading";

interface Props {
  onOpenSession: (sessionId: string, name: string) => void;
}

export default function LibraryPanel({ onOpenSession }: Props) {
  const [roots, setRoots] = useState<LibraryRoot[]>([]);
  const [selectedRootId, setSelectedRootId] = useState<string | null>(null);
  const [tree, setTree] = useState<LibraryEntry | null>(null);
  const [selectedEntry, setSelectedEntry] = useState<LibraryEntry | null>(null);
  const [loading, setLoading] = useState(false);
  const [rootsLoaded, setRootsLoaded] = useState(false);
  const [addingRoot, setAddingRoot] = useState(false);
  const [newRootPath, setNewRootPath] = useState("");
  const [error, setError] = useState<string | null>(null);
  // The file being opened: an example may first download its prices.
  const [opening, setOpening] = useState<string | null>(null);

  // Only the newest folder load may fill the tree: a slow earlier answer must not
  // overwrite the folder the user picked since.
  const browseSeq = useRef(0);
  const loadTree = useCallback((rootId: string) => {
    const seq = ++browseSeq.current;
    setLoading(true);
    browseRoot(rootId)
      .then((t) => { if (seq === browseSeq.current) setTree(t); })
      .catch((err) => { if (seq === browseSeq.current) setError(`Could not read the folder: ${errorText(err)}`); })
      .finally(() => { if (seq === browseSeq.current) setLoading(false); });
  }, []);

  useEffect(() => {
    listRoots().then((r) => {
      setRoots(r);
      if (r.length > 0) setSelectedRootId((current) => current ?? r[0].id);
    }).catch((err) => setError(`Could not list the library folders: ${errorText(err)}`)).finally(() => setRootsLoaded(true));
  }, []);

  useEffect(() => {
    if (!selectedRootId) return;
    setTree(null);
    setSelectedEntry(null);
    setError(null);
    loadTree(selectedRootId);
  }, [selectedRootId, loadTree]);

  const handleSelect = useCallback((entry: LibraryEntry) => {
    setSelectedEntry(entry);
  }, []);

  const handleOpen = useCallback(async (entry: LibraryEntry) => {
    const root = roots.find((r) => r.id === selectedRootId);
    if (!root) return;
    setError(null);
    setOpening(entry.name);
    try {
      await openLibraryFile(root, entry.path, onOpenSession);
    } catch (err) {
      setError(`Could not open ${entry.name}: ${errorText(err)}`);
    } finally {
      setOpening(null);
    }
  }, [selectedRootId, roots, onOpenSession]);

  const handleAddRoot = useCallback(async () => {
    const trimmed = newRootPath.trim();
    if (!trimmed) return;
    setError(null);
    try {
      const root = await addRoot(trimmed, trimmed.split("/").pop() ?? "Custom");
      setRoots((prev) => (prev.some((r) => r.id === root.id) ? prev : [...prev, root]));
      setSelectedRootId(root.id);
      setAddingRoot(false);
      setNewRootPath("");
    } catch (err) {
      setError(`Could not add the folder: ${errorText(err)}`);
    }
  }, [newRootPath]);

  const handleRefresh = useCallback(() => {
    if (selectedRootId) loadTree(selectedRootId);
  }, [selectedRootId, loadTree]);

  return (
    <div className="flex flex-col h-full overflow-hidden">
      <div className="px-3 pt-3 pb-2">
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-tiny font-semibold text-slate-400 uppercase tracking-wider">Library</h2>
          <button type="button" onClick={handleRefresh} className="text-slate-500 hover:text-slate-300 cursor-pointer inline-flex" title="Refresh" aria-label="Refresh library"><RefreshCw size={12} /></button>
        </div>
        {roots.length > 1 && (
          <select
            value={selectedRootId ?? ""}
            onChange={(e) => setSelectedRootId(e.target.value)}
            className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-1 text-tiny text-slate-300 outline-none focus:border-indigo-500 mb-2"
          >
            {roots.map((r) => (
              <option key={r.id} value={r.id}>{r.label}{!r.accessible ? " (unavailable)" : ""}</option>
            ))}
          </select>
        )}
      </div>
      {error && (
        <div role="alert" className="mx-2 mb-1 flex items-start gap-1 rounded border border-red-900 bg-red-950/40 px-2 py-1 text-mini text-red-300">
          <span className="flex-1 break-words">{error}</span>
          <button type="button" onClick={() => setError(null)} aria-label="Dismiss" className="text-red-400 hover:text-red-200 cursor-pointer">×</button>
        </div>
      )}
      {opening && <div role="status" className="mx-2 mb-1 text-mini text-slate-400">Opening {opening}…</div>}
      <div className="flex-1 min-h-0 overflow-y-auto px-1">
        {loading && <SkeletonList rows={6} className="px-2 py-3" />}
        {!loading && rootsLoaded && roots.length === 0 && (
          <EmptyState
            title="No strategy directories"
            description="Add a folder of .pts / .py / .rts strategies to browse and open them as portfolios."
            action={{ label: "Add directory", onClick: () => setAddingRoot(true) }}
          />
        )}
        {!loading && roots.length > 0 && tree && (tree.children?.length ?? 0) === 0 && (
          <EmptyState
            title="No strategies here"
            description="This directory has no .pts, .py or .rts strategy files yet."
          />
        )}
        {tree && !loading && (tree.children?.length ?? 0) > 0 && (
          <LibraryTree tree={tree} onSelect={handleSelect} onOpen={handleOpen} selectedPath={selectedEntry?.path ?? null} />
        )}
      </div>
      {selectedEntry && <FilePreview entry={selectedEntry} onOpen={handleOpen} />}
      <div className="border-t border-slate-700 p-2">
        {addingRoot ? (
          <div className="flex gap-1">
            <input
              autoFocus
              value={newRootPath}
              onChange={(e) => setNewRootPath(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter") handleAddRoot(); if (e.key === "Escape") setAddingRoot(false); }}
              placeholder="/path/to/strategies"
              className="flex-1 bg-slate-800 border border-slate-700 rounded px-2 py-1 text-mini text-slate-300 outline-none focus:border-indigo-500"
            />
            <button type="button" onClick={handleAddRoot} className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer">Add</button>
          </div>
        ) : (
          <button type="button" onClick={() => setAddingRoot(true)} className="w-full text-mini text-slate-500 hover:text-slate-300 cursor-pointer py-1">
            + Add directory
          </button>
        )}
      </div>
    </div>
  );
}
