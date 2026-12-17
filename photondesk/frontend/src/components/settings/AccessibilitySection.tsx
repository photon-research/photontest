// L12 — Accessibility settings. Currently a single colorblind-safe palette
// toggle that swaps the multi-series chart palette for an Okabe–Ito CB-safe one.
// Color-encoded tables/matrices additionally carry non-color glyph encoding
// (rank/sign) regardless of this flag.
import { useSettingsStore } from "@/stores/settingsStore";

export default function AccessibilitySection() {
  const colorBlindSafe = useSettingsStore((s) => s.colorBlindSafe);
  const setColorBlindSafe = useSettingsStore((s) => s.setColorBlindSafe);

  return (
    <div className="space-y-2">
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">
        Accessibility
      </h3>
      <label className="flex items-start gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={colorBlindSafe}
          onChange={(e) => setColorBlindSafe(e.target.checked)}
          className="mt-0.5 accent-indigo-500"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-mini text-slate-300">Colorblind-safe palette</span>
          <span className="text-micro text-slate-500">
            Use a colorblind-safe (Okabe–Ito) palette for multi-series charts.
            Stat gradients and the correlation matrix also carry non-color glyphs.
          </span>
        </span>
      </label>
    </div>
  );
}
