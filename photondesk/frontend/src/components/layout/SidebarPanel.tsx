import { useState, useEffect, useRef } from "react";
import { fixed } from "@/utils/metricFormat";
import { Star, Pencil, RefreshCw, Folder, CornerLeftUp } from "lucide-react";
import type { SidebarMode } from "./ActivityBar";
import { useSessionStore } from "@/stores/sessionStore";
import ContextMenu from "./ContextMenu";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import type { SessionSummary } from "@/types/session";
import { useCatalogBrowser } from "@/components/data/useCatalogBrowser";
import ThemeToggle from "@/components/settings/ThemeToggle";
import DensityToggle from "@/components/settings/DensityToggle";
import EditorPreferencesSection from "@/components/settings/EditorPreferencesSection";
import AccessibilitySection from "@/components/settings/AccessibilitySection";
import KeyboardShortcutsSection from "@/components/settings/KeyboardShortcutsSection";
import EveningSection from "@/components/settings/EveningSection";
import SupportSection from "@/components/settings/SupportSection";
import DefaultDataSection from "@/components/settings/DefaultDataSection";
import { NEW_RTS_EVENT } from "@/templates/rtsTemplate";
import NewPortfolioMenu from "./NewPortfolioMenu";
import LibraryPanel from "@/components/library/LibraryPanel";
import { getDefaultRoot } from "@/api/library";
import { errorText, filesIn, openLibraryFile, type LibraryFile } from "@/utils/libraryFiles";
import { UNTITLED_SCRIPT } from "@/constants/words";

function relativeTime(iso: string): string {
  const ms = Date.now() - new Date(iso).getTime();
  const mins = Math.floor(ms / 60000);
  if (mins < 1) return "just now";
  if (mins < 60) return `${mins}m ago`;
  const hrs = Math.floor(mins / 60);
  if (hrs < 24) return `${hrs}h ago`;
  const days = Math.floor(hrs / 24);
  if (days < 30) return `${days}d ago`;
  return new Date(iso).toLocaleDateString();
}

interface Props {
  mode: SidebarMode;
  collapsed: boolean;
  onOpenSession: (sessionId: string, name: string) => void;
  onOpenCompare: (sessionId: string) => void;
  onRunCurrent: () => Promise<void> | void;
  onOpenDataExplorer: () => void;
  activeWorkspace: number;
  sessions: SessionSummary[];
  loading: boolean;
  activeSessionId: string | null;
  currentDataSource: string | null;
  onCreateBlank: () => Promise<void> | void;
  onCreateFromTemplate: (templateId: string) => Promise<void> | void;
  onDuplicateCurrent: () => Promise<void> | void;
}

/** Files in the scripts folder that no listed script was opened from: one click opens one. */
function ScriptsFolder({ sessions, search, onOpenSession }: {
  sessions: SessionSummary[];
  search: string;
  onOpenSession: (sessionId: string, name: string) => void;
}) {
  const [files, setFiles] = useState<LibraryFile[]>([]);
  const [error, setError] = useState<string | null>(null);
  // Read again when a script opens or closes, and when the user comes back from another program.
  useEffect(() => {
    const load = () => {
      getDefaultRoot()
        .then(({ root }) => (root ? filesIn(root) : []))
        .then(setFiles)
        .catch(() => setFiles([]));
    };
    load();
    window.addEventListener("focus", load);
    return () => window.removeEventListener("focus", load);
  }, [sessions]);
  const opened = new Set(sessions.map((s) => s.origin_path));
  const shown = files.filter((f) => !opened.has(f.fullPath) && f.path.toLowerCase().includes(search.toLowerCase()));
  if (shown.length === 0) return null;
  return (
    <div className="mt-2 border-t border-slate-800 pt-2" data-testid="scripts-folder">
      <h3 className="px-2 pb-1 text-mini text-slate-500" title={shown[0].root.path}>In your scripts folder</h3>
      {error && <p role="alert" className="px-2 pb-1 text-mini text-red-400 break-words">{error}</p>}
      {shown.map((f) => (
        <button
          key={f.fullPath}
          type="button"
          title={f.fullPath}
          onClick={() => {
            setError(null);
            openLibraryFile(f.root, f.path, onOpenSession)
              .catch((err) => setError(`Could not open ${f.path}: ${errorText(err)}`));
          }}
          className="block w-full truncate rounded px-2 py-1 text-left text-tiny text-slate-400 hover:bg-slate-800 cursor-pointer"
        >
          {f.path}
        </button>
      ))}
    </div>
  );
}

function SessionsPanel({
  onOpenSession,
  onOpenCompare,
  onRunCurrent,
  activeWorkspace,
  sessions,
  loading,
  activeSessionId,
  currentDataSource,
  onCreateBlank,
  onCreateFromTemplate,
  onDuplicateCurrent,
}: {
  onOpenSession: (sessionId: string, name: string) => void;
  onOpenCompare: (sessionId: string) => void;
  onRunCurrent: () => Promise<void> | void;
  activeWorkspace: number;
  sessions: SessionSummary[];
  loading: boolean;
  activeSessionId: string | null;
  currentDataSource: string | null;
  onCreateBlank: () => Promise<void> | void;
  onCreateFromTemplate: (templateId: string) => Promise<void> | void;
  onDuplicateCurrent: () => Promise<void> | void;
}) {
  const {
    renameSession,
    deleteSession,
    cloneSession,
    toggleFavorite,
    bulkDeleteSessions,
  } = useSessionStore();
  const [search, setSearch] = useState("");
  const [contextMenu, setContextMenu] = useState<{ x: number; y: number; sessionId: string } | null>(null);
  const [selectMode, setSelectMode] = useState(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deleteConfirm, setDeleteConfirm] = useState<{ id: string; name: string } | null>(null);
  const [newMenuOpen, setNewMenuOpen] = useState(false);
  const [renamingSessionId, setRenamingSessionId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const skipNextRenameBlurRef = useRef(false);

  const currentSession = sessions.find((session) => session.id === activeSessionId) ?? null;
  const currentTitle = currentSession?.name ?? "No script open";
  const currentMeta = currentSession
    ? [
        currentDataSource ? `Data: ${currentDataSource}` : "Data source unavailable",
        currentSession.run_count > 0 ? `#${currentSession.run_count}` : "No runs yet",
        currentSession.last_sharpe != null ? `S: ${fixed(currentSession.last_sharpe, 2)}` : null,
      ]
        .filter(Boolean)
        .join(" · ")
    : `Workspace ${activeWorkspace + 1} · create a script`;

  const filtered = sessions.filter((s) => {
    if (!search) return true;
    const displayName = s.name ?? UNTITLED_SCRIPT;
    return displayName.toLowerCase().includes(search.toLowerCase());
  });

  const toggleSelect = (id: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id); else next.add(id);
      return next;
    });
  };

  const handleBulkDelete = async () => {
    await bulkDeleteSessions([...selected]);
    setSelected(new Set());
    setSelectMode(false);
    setConfirmDelete(false);
  };

  const exitSelectMode = () => {
    setSelectMode(false);
    setSelected(new Set());
  };

  const handleCreateBlank = async () => {
    setNewMenuOpen(false);
    await onCreateBlank();
  };

  // Every "new" entry point starts an RTS script (the + New menu still offers the rest).
  const newScript = () => window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT));

  const handleDuplicateCurrent = async () => {
    setNewMenuOpen(false);
    if (!currentSession) {
      return;
    }
    await onDuplicateCurrent();
  };

  return (
    <>
      <div className="px-2 pt-2 pb-1 flex items-center gap-1 flex-wrap">
        <button
          type="button"
          disabled={!currentSession}
          onClick={() => void onRunCurrent()}
          className="rounded bg-indigo-500 px-2 py-0.5 text-mini font-medium text-white hover:bg-indigo-400 cursor-pointer disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-500"
        >
          Run
        </button>
        <button
          type="button"
          disabled={!currentSession}
          onClick={() => { if (currentSession) onOpenCompare(currentSession.id); }}
          className="rounded border border-slate-700 px-2 py-0.5 text-mini font-medium text-slate-300 hover:border-slate-500 hover:text-white cursor-pointer disabled:cursor-not-allowed disabled:border-slate-800 disabled:text-slate-500"
        >
          Compare
        </button>
        <div className="relative">
          <button
            type="button"
            onMouseDown={(e) => e.stopPropagation()}
            onClick={() => setNewMenuOpen((value) => !value)}
            className="rounded border border-slate-700 px-2 py-0.5 text-mini font-medium text-slate-300 hover:border-indigo-500/60 hover:text-white cursor-pointer"
          >
            + New
          </button>
          <NewPortfolioMenu
            open={newMenuOpen}
            onClose={() => setNewMenuOpen(false)}
            onCreateBlank={handleCreateBlank}
            onDuplicateCurrent={handleDuplicateCurrent}
            onCreateFromTemplate={async (templateId) => {
              setNewMenuOpen(false);
              await onCreateFromTemplate(templateId);
            }}
            duplicateDisabled={!currentSession}
          />
        </div>
        <div className="flex-1" />
        {currentSession && (
          <span className="text-micro text-slate-500 truncate max-w-[90px]" title={currentTitle}>
            {currentSession.last_sharpe != null ? `S:${fixed(currentSession.last_sharpe, 2)}` : ""}
          </span>
        )}
      </div>

      <div className="px-3 pb-1 flex items-center justify-between">
        <h2 className="text-tiny font-semibold text-slate-400 uppercase tracking-wider">
          Scripts
        </h2>
        <button
          type="button"
          onClick={newScript}
          title="New RTS script"
          aria-label="New RTS script"
          className="text-snug leading-none text-slate-500 hover:text-indigo-400 cursor-pointer"
        >
          +
        </button>
      </div>
      <div className="px-2 pb-2 flex gap-1">
        <input
          type="text"
          placeholder="Search scripts..."
          aria-label="Search scripts"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          className="flex-1 bg-slate-800 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 border border-slate-700 focus:border-indigo-500 focus:outline-none"
        />
        <button
          onClick={() => (selectMode ? exitSelectMode() : setSelectMode(true))}
          className={`text-mini px-1.5 py-0.5 rounded cursor-pointer flex-shrink-0 ${
            selectMode ? "bg-indigo-500 text-white" : "text-slate-500 hover:text-slate-300"
          }`}
        >
          {selectMode ? "Done" : "Select"}
        </button>
      </div>
      <div className="flex-1 overflow-y-auto px-1">
        {loading ? (
          <div className="px-2 py-3 text-tiny text-slate-500 text-center">Loading...</div>
        ) : filtered.length === 0 ? (
          <div className="px-2 py-3 text-center">
            <div className="text-tiny text-slate-500">{search ? "No matches" : "No scripts yet"}</div>
            {!search && (
              <button
                type="button"
                onClick={newScript}
                className="mt-1.5 text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer"
              >
                Create your first script
              </button>
            )}
          </div>
        ) : (
          filtered.map((s) => {
            const displayName = s.name ?? UNTITLED_SCRIPT;
            const isActive = s.id === activeSessionId;
            const metaLine = [
              s.run_count > 0 ? `#${s.run_count}` : null,
              s.last_sharpe != null ? `S: ${fixed(s.last_sharpe, 2)}` : null,
              relativeTime(s.updated_at),
            ]
              .filter(Boolean)
              .join(" · ");

            return (
              <div
                key={s.id}
                data-session-id={s.id}
                data-active={isActive ? "true" : "false"}
                onClick={(e) => {
                  if (e.ctrlKey || e.metaKey) {
                    e.preventDefault();
                    if (!selectMode) setSelectMode(true);
                    toggleSelect(s.id);
                    return;
                  }
                  if (selectMode) {
                    toggleSelect(s.id);
                    return;
                  }
                  onOpenSession(s.id, displayName);
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  setContextMenu({ x: e.clientX, y: e.clientY, sessionId: s.id });
                }}
                className={`px-2 py-1.5 rounded cursor-pointer mb-0.5 ${
                  isActive
                    ? "bg-indigo-600/30 border border-indigo-500/40"
                    : "hover:bg-slate-800"
                }`}
              >
                <div className="flex items-start gap-1">
                  {selectMode && (
                    <input
                      type="checkbox"
                      checked={selected.has(s.id)}
                      onChange={() => toggleSelect(s.id)}
                      onClick={(e) => e.stopPropagation()}
                      className="flex-shrink-0 mt-0.5"
                    />
                  )}
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      toggleFavorite(s.id);
                    }}
                    className={`flex-shrink-0 mt-0.5 cursor-pointer inline-flex ${
                      s.favorite ? "text-amber-400" : "text-slate-700 hover:text-slate-500"
                    }`}
                    title={s.favorite ? "Remove favorite" : "Add favorite"}
                    aria-label={s.favorite ? "Remove favorite" : "Add favorite"}
                    aria-pressed={s.favorite}
                  >
                    <Star size={12} fill={s.favorite ? "currentColor" : "none"} />
                  </button>
                  {s.notes && s.notes.length > 0 && (
                    <span className="flex-shrink-0 text-slate-500 mt-0.5 inline-flex" title="Has notes" role="img" aria-label="Has notes"><Pencil size={11} /></span>
                  )}
                  <div className="flex-1 min-w-0">
                    {renamingSessionId === s.id ? (
                      <input
                        autoFocus
                        value={renameValue}
                        onChange={(e) => setRenameValue(e.target.value)}
                        onKeyDown={async (e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            skipNextRenameBlurRef.current = true;
                            try {
                              const trimmed = renameValue.trim();
                              if (trimmed) await renameSession(s.id, trimmed);
                            } finally {
                              setRenamingSessionId(null);
                              requestAnimationFrame(() => {
                                skipNextRenameBlurRef.current = false;
                              });
                            }
                          }
                          if (e.key === "Escape") {
                            e.preventDefault();
                            skipNextRenameBlurRef.current = true;
                            setRenamingSessionId(null);
                            requestAnimationFrame(() => {
                              skipNextRenameBlurRef.current = false;
                            });
                          }
                        }}
                        onBlur={async () => {
                          if (skipNextRenameBlurRef.current) return;
                          const trimmed = renameValue.trim();
                          if (trimmed && trimmed !== displayName) await renameSession(s.id, trimmed);
                          setRenamingSessionId(null);
                        }}
                        onClick={(e) => e.stopPropagation()}
                        className="text-tiny bg-transparent border-b border-indigo-500 outline-none text-slate-200 w-full"
                      />
                    ) : (
                      // A real button so the keyboard reaches the script; its click
                      // goes on to the row, which opens or selects it.
                      <button
                        type="button"
                        aria-current={isActive ? "true" : undefined}
                        className={`block w-full text-left text-tiny truncate cursor-pointer ${isActive ? "text-indigo-300" : "text-slate-300"} ${!s.name ? "italic" : ""}`}
                      >
                        {displayName}
                      </button>
                    )}
                    {metaLine && (
                      <div className="text-mini text-slate-500 mt-0.5">{metaLine}</div>
                    )}
                    {s.tags && s.tags.length > 0 && (
                      <div className="flex flex-wrap gap-0.5 mt-0.5">
                        {s.tags.map((tag) => (
                          <span key={tag} className="px-1 py-0 rounded-full bg-indigo-500/20 text-nano text-indigo-300">
                            {tag}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            );
          })
        )}
        {!loading && <ScriptsFolder sessions={sessions} search={search} onOpenSession={onOpenSession} />}
      </div>
      <div className="p-2 border-t border-slate-700">
        {selectMode && (
          <div className="flex items-center gap-1.5 mb-1.5">
            <input
              type="checkbox"
              checked={selected.size === filtered.length && filtered.length > 0}
              ref={(el) => {
                if (el) el.indeterminate = selected.size > 0 && selected.size < filtered.length;
              }}
              onChange={(e) => {
                if (e.target.checked) {
                  setSelected(new Set(filtered.map((s) => s.id)));
                } else {
                  setSelected(new Set());
                }
              }}
              className="accent-indigo-500"
            />
            <span className="text-mini text-slate-400">
              {selected.size} of {filtered.length}
            </span>
          </div>
        )}
        {selectMode && selected.size > 0 && (
          <button
            onClick={() => setConfirmDelete(true)}
            className="w-full bg-red-500 text-white text-center py-1.5 rounded text-tiny font-medium hover:bg-red-400 cursor-pointer"
          >
            Delete {selected.size} selected
          </button>
        )}
      </div>
      <ConfirmDialog
        open={confirmDelete}
        title={`Delete ${selected.size} script${selected.size > 1 ? "s" : ""}?`}
        message="This cannot be undone. All runs and data will be lost."
        confirmLabel="Delete"
        danger
        onConfirm={handleBulkDelete}
        onCancel={() => setConfirmDelete(false)}
      />
      {contextMenu && (() => {
        const target = sessions.find((s) => s.id === contextMenu.sessionId);
        const targetName = target?.name ?? UNTITLED_SCRIPT;
        return (
          <ContextMenu
            x={contextMenu.x}
            y={contextMenu.y}
            onClose={() => setContextMenu(null)}
            items={[
              {
                label: "Rename",
                onClick: () => {
                  setRenamingSessionId(contextMenu.sessionId);
                  setRenameValue(targetName);
                  setContextMenu(null);
                },
              },
              {
                label: "Clone",
                onClick: async () => {
                  const clone = await cloneSession(contextMenu.sessionId);
                  const cloneName = clone.name ?? UNTITLED_SCRIPT;
                  onOpenSession(clone.id, cloneName);
                },
              },
              {
                label: "Compare",
                onClick: () => {
                  onOpenCompare(contextMenu.sessionId);
                },
              },
              {
                label: "Delete",
                danger: true,
                onClick: () => {
                  setDeleteConfirm({ id: contextMenu.sessionId, name: targetName });
                },
              },
            ]}
          />
        );
      })()}
      {deleteConfirm && (
        <ConfirmDialog
          open={true}
          title="Delete script"
          message={`Delete "${deleteConfirm.name}"? Its runs and notes are deleted for good.${sessions.find((s) => s.id === deleteConfirm.id)?.origin_path ? " The script file itself stays." : ""}`}
          confirmLabel="Delete"
          danger
          onConfirm={async () => {
            await deleteSession(deleteConfirm.id);
            setDeleteConfirm(null);
          }}
          onCancel={() => setDeleteConfirm(null)}
        />
      )}
    </>
  );
}

function DataPanel({ onOpenDataExplorer }: { onOpenDataExplorer: () => void }) {
  // B9: one folder (or one page of search results) at a time.
  const catalog = useCatalogBrowser({ pageSize: 100 });
  const { files, dirs, loading } = catalog;

  return (
    <>
      <div className="px-3 pt-3 pb-1 flex justify-between items-center">
        <h2 className="text-tiny font-semibold text-slate-400 uppercase tracking-wider">
          Data
        </h2>
        <div className="flex gap-1">
          <button
            onClick={catalog.rescan}
            title="Rescan datasets"
            aria-label="Rescan datasets"
            className="text-slate-500 hover:text-slate-300 cursor-pointer inline-flex"
          >
            <RefreshCw size={12} className={loading ? "animate-spin" : ""} />
          </button>
          <button
            onClick={onOpenDataExplorer}
            className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer"
          >
            Explorer
          </button>
        </div>
      </div>
      <div className="px-2 pb-1">
        <input
          type="text"
          placeholder="Filter datasets..."
          value={catalog.query}
          onChange={(e) => catalog.setQuery(e.target.value)}
          className="w-full bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-mini text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500"
        />
      </div>
      <div className="flex-1 overflow-y-auto px-1">
        {loading ? (
          <div className="text-tiny text-slate-500 text-center py-4">Loading...</div>
        ) : (
          <>
            {catalog.canGoUp && !catalog.searchQuery && (
              <button
                type="button"
                onClick={catalog.goUp}
                className="w-full text-left px-2 py-1 rounded hover:bg-slate-800 cursor-pointer text-tiny text-slate-400 flex items-center gap-1.5"
              >
                <CornerLeftUp size={12} /> Up
              </button>
            )}
            {dirs.map((d) => (
              <button
                key={d.path}
                type="button"
                onClick={() => catalog.openDir(d.path)}
                title={d.path}
                className="w-full text-left px-2 py-1 rounded hover:bg-slate-800 cursor-pointer text-tiny text-slate-300 flex items-center gap-1.5"
              >
                <Folder size={12} className="text-indigo-400/80 flex-shrink-0" />
                <span className="truncate">{d.name}</span>
              </button>
            ))}
            {files.length === 0 && dirs.length === 0 && (
              <div className="text-tiny text-slate-500 text-center py-4">
                {catalog.searchQuery ? "No matches" : "No datasets found"}
              </div>
            )}
            {files.map((f) => (
              <div
                key={f.path}
                className="px-2 py-1.5 rounded hover:bg-slate-800 cursor-pointer group"
                title={`${f.path}\nDouble-click to use in the open script`}
                onDoubleClick={() => {
                  // Dispatch the resolvable path (mirror DataSourcePicker.onChange(f.path)),
                  // NOT the bare filename — downstream run/data routes need a resolvable path.
                  window.dispatchEvent(new CustomEvent("photondesk:set-data-source", {
                    detail: { dataSource: f.path },
                  }));
                }}
              >
                <div className="text-tiny text-slate-300 truncate">{f.name}</div>
                <div className="text-mini text-slate-500 flex gap-2">
                  <span className="uppercase">{f.format}</span>
                  <span>{f.size_mb.toFixed(1)} MB</span>
                  {f.rows != null && <span>{f.rows.toLocaleString()} rows</span>}
                </div>
              </div>
            ))}
            {catalog.hasMore && (
              <button
                type="button"
                onClick={catalog.loadMore}
                disabled={catalog.loadingMore}
                className="w-full px-2 py-1.5 text-mini text-indigo-300 hover:bg-slate-800 rounded cursor-pointer disabled:opacity-50"
              >
                {catalog.loadingMore
                  ? "Loading…"
                  : `Load more (${(catalog.total - files.length).toLocaleString()} left)`}
              </button>
            )}
          </>
        )}
      </div>
    </>
  );
}

function SettingsPanel() {
  return (
    <>
      <div className="px-3 pt-3 pb-1">
        <h2 className="text-tiny font-semibold text-slate-400 uppercase tracking-wider">
          Settings
        </h2>
      </div>
      <div className="flex flex-col gap-4 px-3 py-2 overflow-y-auto">
        <div className="space-y-2">
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Appearance</h3>
          <ThemeToggle />
          <DensityToggle />
        </div>
        <DefaultDataSection />
        <EveningSection />
        <EditorPreferencesSection />
        <AccessibilitySection />
        <KeyboardShortcutsSection />
        <SupportSection />
      </div>
    </>
  );
}

export default function SidebarPanel({
  mode,
  collapsed,
  onOpenSession,
  onOpenCompare,
  onRunCurrent,
  onOpenDataExplorer,
  activeWorkspace,
  sessions,
  loading,
  activeSessionId,
  currentDataSource,
  onCreateBlank,
  onCreateFromTemplate,
  onDuplicateCurrent,
}: Props) {
  if (collapsed) return null;
  return (
    <div className="w-[220px] min-w-[220px] bg-slate-900/80 border-r border-slate-700 flex flex-col overflow-hidden">
      {mode === "sessions" && (
        <SessionsPanel
          onOpenSession={onOpenSession}
          onOpenCompare={onOpenCompare}
          onRunCurrent={onRunCurrent}
          activeWorkspace={activeWorkspace}
          sessions={sessions}
          loading={loading}
          activeSessionId={activeSessionId}
          currentDataSource={currentDataSource}
          onCreateBlank={onCreateBlank}
          onCreateFromTemplate={onCreateFromTemplate}
          onDuplicateCurrent={onDuplicateCurrent}
        />
      )}
      {mode === "library" && <LibraryPanel onOpenSession={onOpenSession} />}
      {mode === "data" && <DataPanel onOpenDataExplorer={onOpenDataExplorer} />}
      {mode === "settings" && <SettingsPanel />}
    </div>
  );
}
