// frontend/src/components/settings/KeyboardShortcutsSection.tsx
import { useState } from "react";
import { useShortcutStore } from "@/stores/shortcutStore";
import KeyCaptureDialog, { formatDisplay } from "./KeyCaptureDialog";

export default function KeyboardShortcutsSection() {
  const { bindings, updateBinding, resetAll, hasConflict, isReserved } = useShortcutStore();
  const [editingId, setEditingId] = useState<string | null>(null);

  const editingBinding = bindings.find((b) => b.id === editingId);

  const validateKeys = (keys: string): string | null => {
    if (isReserved(keys)) return "Reserved by browser";
    const conflict = hasConflict(keys, editingId ?? undefined);
    if (conflict) return `Already used by "${conflict}"`;
    return null;
  };

  const handleSave = (keys: string) => {
    if (editingId) updateBinding(editingId, keys);
    setEditingId(null);
  };

  return (
    <div className="space-y-1">
      <div className="flex justify-between items-center">
        <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">
          Keyboard Shortcuts
        </h3>
        <button
          onClick={resetAll}
          className="text-micro text-slate-500 hover:text-slate-300 cursor-pointer"
        >
          Reset
        </button>
      </div>
      <div className="space-y-0.5">
        {bindings.map((b) => (
          <div key={b.id} className="flex justify-between items-center py-0.5">
            <span className="text-mini text-slate-400">{b.label}</span>
            <button
              onClick={() => setEditingId(b.id)}
              className="text-micro font-mono bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-slate-300 hover:border-indigo-500 cursor-pointer"
            >
              {formatDisplay(b.keys)}
            </button>
          </div>
        ))}
      </div>
      <KeyCaptureDialog
        open={editingId !== null}
        currentKeys={editingBinding?.keys ?? ""}
        label={editingBinding?.label ?? ""}
        onSave={handleSave}
        onCancel={() => setEditingId(null)}
        validateKeys={validateKeys}
      />
    </div>
  );
}
