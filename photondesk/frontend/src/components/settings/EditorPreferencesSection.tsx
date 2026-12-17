import { LOOP_RUNS_MAX, LOOP_RUNS_MIN, useSettingsStore } from "@/stores/settingsStore";

export default function EditorPreferencesSection() {
  const sourceFirst = useSettingsStore((s) => s.sourceFirst);
  const setSourceFirst = useSettingsStore((s) => s.setSourceFirst);
  const loopRuns = useSettingsStore((s) => s.loopRuns);
  const setLoopRuns = useSettingsStore((s) => s.setLoopRuns);

  return (
    <div className="space-y-2">
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">
        Editor
      </h3>
      <label className="flex items-start gap-2 cursor-pointer">
        <input
          type="checkbox"
          checked={sourceFirst}
          onChange={(e) => setSourceFirst(e.target.checked)}
          className="mt-0.5 accent-indigo-500"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-mini text-slate-300">Source-first new PTS scripts</span>
          <span className="text-micro text-slate-500">
            Open new and template PTS scripts in the raw Source editor instead of the
            guided editor. Scripts imported from PTS always open in Source.
          </span>
        </span>
      </label>
      <label className="flex items-start gap-2">
        <input
          type="number"
          min={LOOP_RUNS_MIN}
          max={LOOP_RUNS_MAX}
          value={loopRuns}
          onChange={(e) => setLoopRuns(Number(e.target.value))}
          aria-label="Previous versions shown after a run"
          className="mt-0.5 w-12 rounded border border-slate-700 bg-slate-900 px-1 py-0 text-mini text-slate-200"
        />
        <span className="flex flex-col gap-0.5">
          <span className="text-mini text-slate-300">Previous versions shown after a run</span>
          <span className="text-micro text-slate-500">
            The Runs tab lists the new run, this many earlier runs and the baseline.
          </span>
        </span>
      </label>
    </div>
  );
}
