import { Rows3, Rows4 } from "lucide-react";
import { useSettingsStore } from "@/stores/settingsStore";

// L6 — UI density toggle. Flips the global type scale between `comfortable`
// (default) and `compact` via <html data-density> (see index.css). Mirrors the
// ThemeToggle layout for visual consistency.
export default function DensityToggle() {
  const density = useSettingsStore((s) => s.density);
  const setDensity = useSettingsStore((s) => s.setDensity);
  const next = density === "comfortable" ? "compact" : "comfortable";

  return (
    <div className="flex items-center justify-between">
      <span className="text-mini text-slate-300">Density</span>
      <button
        type="button"
        onClick={() => setDensity(next)}
        className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-surface-2 border border-line-strong hover:border-slate-600 cursor-pointer text-mini"
        aria-label={`Density: ${density}. Switch to ${next}.`}
      >
        <span className="text-slate-300">
          {density === "comfortable" ? "Comfortable" : "Compact"}
        </span>
        <span className="text-slate-500" aria-hidden="true">
          {density === "comfortable" ? <Rows3 size={12} /> : <Rows4 size={12} />}
        </span>
      </button>
    </div>
  );
}
