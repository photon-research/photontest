import { useEffect } from "react";
import { useShortcutStore, formatKeysForDisplay, type ShortcutBinding } from "@/stores/shortcutStore";
import { EDITOR_RUN_KEYS } from "@/utils/runKeys";
import { NAV_CHORDS, NAV_LEADER, formatChord } from "@/constants/navChords";

const EDITOR_KEYS = [
  { id: "editor-run", label: "Run (Test for an RTS script)", keys: EDITOR_RUN_KEYS },
  { id: "editor-save", label: "Save the script", keys: "Ctrl+S" },
];

interface Props {
  open: boolean;
  onClose: () => void;
  showAgent?: boolean;
}

function groupByCategory(bindings: ShortcutBinding[]): Array<[string, ShortcutBinding[]]> {
  const groups = new Map<string, ShortcutBinding[]>();
  for (const binding of bindings) {
    const list = groups.get(binding.category) ?? [];
    list.push(binding);
    groups.set(binding.category, list);
  }
  return [...groups.entries()];
}

/**
 * Full-screen overlay listing every live keyboard binding from
 * shortcutStore, grouped by category. Opened with `?` (Shift+/) from
 * AppShell. Reads bindings reactively so it always reflects rebinds.
 */
export default function KeyboardCheatsheet({ open, onClose, showAgent = false }: Props) {
  const bindings = useShortcutStore((s) => s.bindings);

  useEffect(() => {
    if (!open) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [open, onClose]);

  if (!open) return null;

  const groups = groupByCategory(
    showAgent ? bindings : bindings.filter((binding) => binding.id !== "agent"),
  );

  return (
    <div
      className="fixed inset-0 z-[110] flex items-center justify-center"
      role="dialog"
      aria-label="Keyboard shortcuts"
    >
      <div className="absolute inset-0 bg-black/60" onClick={onClose} />
      <div className="relative w-[520px] max-h-[70vh] bg-slate-900 border border-slate-700 rounded-lg shadow-2xl flex flex-col overflow-hidden">
        <div className="flex items-center justify-between px-4 py-3 border-b border-slate-700">
          <h2 className="text-snug font-semibold text-slate-200">Keyboard Shortcuts</h2>
          <span className="text-mini text-slate-500">Press Esc to close</span>
        </div>
        <div className="flex-1 overflow-y-auto px-4 py-3 space-y-4">
          {groups.map(([category, items]) => (
            <div key={category}>
              <h3 className="text-mini font-semibold text-slate-500 uppercase tracking-wider mb-1.5">
                {category}
              </h3>
              <div className="space-y-1">
                {items.map((b) => (
                  <div
                    key={b.id}
                    data-shortcut-id={b.id}
                    className="flex items-center justify-between"
                  >
                    <span className="text-cozy text-slate-300">{b.label}</span>
                    <kbd className="text-mini font-mono text-slate-400 bg-slate-800 border border-slate-700 px-1.5 py-0.5 rounded">
                      {formatKeysForDisplay(b.keys)}
                    </kbd>
                  </div>
                ))}
              </div>
            </div>
          ))}

          {/* Fixed keys inside a script editor (not rebindable). */}
          <div>
            <h3 className="text-mini font-semibold text-slate-500 uppercase tracking-wider mb-1.5">Script editor</h3>
            <div className="space-y-1">
              {EDITOR_KEYS.map(({ id, label, keys }) => (
                <div key={id} data-shortcut-id={id} className="flex items-center justify-between">
                  <span className="text-cozy text-slate-300">{label}</span>
                  <kbd className="text-mini font-mono text-slate-400 bg-slate-800 border border-slate-700 px-1.5 py-0.5 rounded">{keys}</kbd>
                </div>
              ))}
            </div>
          </div>

          {/* L7: leader-key chord sequences. Not rebindable (multi-key), so
              presented statically. */}
          <div>
            <h3 className="text-mini font-semibold text-slate-500 uppercase tracking-wider mb-1.5">
              Chords (Leader: {NAV_LEADER.toUpperCase()})
            </h3>
            <div className="space-y-1">
              <div data-shortcut-id="chord-jump-tab" className="flex items-center justify-between">
                <span className="text-cozy text-slate-300">Jump to tab N</span>
                <kbd className="text-mini font-mono text-slate-400 bg-slate-800 border border-slate-700 px-1.5 py-0.5 rounded">
                  {NAV_LEADER.toUpperCase()} then 1–9
                </kbd>
              </div>
              {NAV_CHORDS.map((chord) => (
                <div
                  key={chord.key}
                  data-shortcut-id={`chord-${chord.key}`}
                  className="flex items-center justify-between"
                >
                  <span className="text-cozy text-slate-300">{chord.label}</span>
                  <kbd className="text-mini font-mono text-slate-400 bg-slate-800 border border-slate-700 px-1.5 py-0.5 rounded">
                    {formatChord(chord.key)}
                  </kbd>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
