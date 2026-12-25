import { useState, useEffect, useRef, useMemo, useCallback } from "react";
import { ArrowLeft } from "lucide-react";
import type { Command } from "@/hooks/useCommandRegistry";
import { fuzzyRank } from "@/utils/fuzzyRank";

interface Props {
  open: boolean;
  onClose: () => void;
  commands: Command[];
}

/** Recently-invoked command ids, most-recent first. Module-scoped so the
 *  ordering survives palette open/close within a session. */
const recentCommandIds: string[] = [];

function rememberRecent(id: string) {
  const existing = recentCommandIds.indexOf(id);
  if (existing !== -1) recentCommandIds.splice(existing, 1);
  recentCommandIds.unshift(id);
  if (recentCommandIds.length > 8) recentCommandIds.length = 8;
}

/** Order commands so recently-used ones float to the top (stable otherwise). */
function orderByRecents(commands: Command[]): Command[] {
  if (recentCommandIds.length === 0) return commands;
  const rank = new Map(recentCommandIds.map((id, i) => [id, i]));
  return [...commands].sort((a, b) => {
    const ra = rank.has(a.id) ? rank.get(a.id)! : Number.POSITIVE_INFINITY;
    const rb = rank.has(b.id) ? rank.get(b.id)! : Number.POSITIVE_INFINITY;
    return ra - rb;
  });
}

export default function CommandPalette({ open, onClose, commands }: Props) {
  const [query, setQuery] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);
  // When a command has a submenu, we descend into it (e.g. "Go to session…").
  const [submenuId, setSubmenuId] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  // Read from the current commands, so a list still loading fills in while it is open.
  const submenu = useMemo(() => {
    const parent = commands.find((cmd) => cmd.id === submenuId);
    return parent?.submenu ? { title: parent.label, commands: parent.submenu(query) } : null;
  }, [commands, submenuId, query]);

  const activeCommands = submenu ? submenu.commands : commands;

  const filtered = useMemo(() => {
    if (!query.trim()) {
      // Empty query: show everything, recents first (top level only).
      return submenu ? activeCommands : orderByRecents(activeCommands);
    }
    return fuzzyRank(query, activeCommands, (cmd) => [cmd.label, ...(cmd.keywords ?? [])]).map(
      (r) => r.item,
    );
  }, [activeCommands, query, submenu]);

  const resetToRoot = useCallback(() => {
    setSubmenuId(null);
    setQuery("");
    setSelectedIndex(0);
  }, []);

  useEffect(() => {
    if (open) {
      setSubmenuId(null);
      setQuery("");
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 0);
    }
  }, [open]);

  useEffect(() => {
    if (selectedIndex >= filtered.length) {
      setSelectedIndex(Math.max(0, filtered.length - 1));
    }
  }, [filtered.length, selectedIndex]);

  const execute = (cmd: Command) => {
    if (cmd.submenu) {
      setSubmenuId(cmd.id);
      setQuery("");
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 0);
      return;
    }
    if (!submenu) {
      rememberRecent(cmd.id);
    }
    cmd.action();
    onClose();
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      if (submenu) {
        resetToRoot();
      } else {
        onClose();
      }
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIndex((i) => Math.min(i + 1, filtered.length - 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIndex((i) => Math.max(i - 1, 0));
    } else if (e.key === "Enter" && filtered[selectedIndex]) {
      execute(filtered[selectedIndex]);
    }
  };

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-[100] flex items-start justify-center pt-[20vh]">
      <div className="absolute inset-0 bg-black/50" onClick={onClose} />
      <div className="relative w-[480px] max-h-[400px] bg-slate-900 border border-slate-700 rounded-lg shadow-2xl flex flex-col overflow-hidden">
        {submenu && (
          <div className="px-4 py-1.5 text-mini text-slate-500 border-b border-slate-800 flex items-center gap-1.5">
            <button
              onClick={resetToRoot}
              className="text-slate-400 hover:text-slate-200 cursor-pointer inline-flex items-center gap-1"
            >
              <ArrowLeft size={12} />
              Back
            </button>
            <span>/ {submenu.title}</span>
          </div>
        )}
        <input
          ref={inputRef}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={submenu ? `${submenu.title}...` : "Type a command..."}
          className="w-full px-4 py-3 bg-transparent text-snug text-slate-200 placeholder-slate-500 border-b border-slate-700 outline-none"
        />
        <div className="flex-1 overflow-y-auto max-h-[320px]">
          {filtered.length === 0 ? (
            <div className="px-4 py-3 text-tiny text-slate-500">No matching commands</div>
          ) : (
            filtered.map((cmd, i) => (
              <button
                key={cmd.id}
                onClick={() => execute(cmd)}
                className={`w-full text-left px-4 py-2 flex items-center justify-between cursor-pointer ${
                  i === selectedIndex ? "bg-indigo-600/30" : "hover:bg-slate-800"
                }`}
              >
                <span className="text-cozy text-slate-200">{cmd.label}</span>
                {cmd.shortcut && (
                  <span className="text-mini text-slate-500 bg-slate-800 px-1.5 py-0.5 rounded">
                    {cmd.shortcut}
                  </span>
                )}
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
