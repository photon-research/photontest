// Robustness (plan 4.1, G4): sweep the numbers written in an RTS script and see
// how much the result depends on them. Start a sweep, follow its progress, and
// read the tiles, charts and table of this or an earlier sweep of the script.

import { useEffect, useMemo, useState } from "react";
import { useScriptJobStore } from "@/stores/scriptJobStore";
import { useScriptJob } from "@/hooks/useScriptJob";
import type { RunResult } from "@/types/run";
import type { ScriptNumber, ScriptSweepAnalysis, ScriptSweepRequest } from "@/types/scriptSweep";
import JobPicker from "../JobPicker";
import JobProgressBar from "../JobProgressBar";
import SweepForm from "./SweepForm";
import SweepResults from "./SweepResults";

interface Props {
  run: RunResult;
  sessionId: string;
  /** The open run is itself a sweep variant (not the script as written). */
  runIsVariant?: boolean;
  engineOptions?: Record<string, unknown>;
}

const EMPTY: ScriptNumber[] = [];

/** Show a number in the RTS editor of this session. */
function jumpToNumber(sessionId: string, n: ScriptNumber) {
  window.dispatchEvent(new CustomEvent("photondesk:rts-jump", {
    detail: { sessionId, line: n.line, col: n.col, end_line: n.end_line, end_col: n.end_col },
  }));
}

function openRun(sessionId: string, runId: string) {
  window.dispatchEvent(new CustomEvent("photondesk:select-run", { detail: { sessionId, runId } }));
}

export default function RobustnessTab({ run, sessionId, runIsVariant = false, engineOptions }: Props) {
  const numbers = useScriptJobStore((s) => s.numbers[sessionId] ?? EMPTY);
  const numbersError = useScriptJobStore((s) => s.numbersError[sessionId] ?? null);
  const allJobs = useScriptJobStore((s) => s.jobs[sessionId]);
  const jobs = useMemo(() => (allJobs ?? []).filter((j) => j.kind === "script"), [allJobs]);
  const [selected, setSelected] = useState<string | null>(null);
  const [showForm, setShowForm] = useState(false);
  const [starting, setStarting] = useState(false);
  const [startError, setStartError] = useState<string | null>(null);

  useEffect(() => {
    const store = useScriptJobStore.getState();
    void store.loadNumbers(sessionId);
    void store.loadJobs(sessionId).catch(() => {});
  }, [sessionId]);

  // Show the newest sweep when none is picked yet.
  useEffect(() => {
    if (selected === null && jobs.length > 0) setSelected(jobs[0].id);
  }, [jobs, selected]);

  const { detail, progress, running } = useScriptJob(sessionId, selected);

  const start = async (request: ScriptSweepRequest) => {
    setStarting(true);
    setStartError(null);
    try {
      const id = await useScriptJobStore.getState().startSweep(sessionId, { ...request, ...(engineOptions ? { engine_options: engineOptions } : {}) });
      setSelected(id);
      setShowForm(false);
    } catch (err) {
      setStartError(err instanceof Error ? err.message : String(err));
    } finally {
      setStarting(false);
    }
  };

  // Numbers written in the main script; included files are named with their path.
  const scriptPath = useMemo(() => numbers.find((n) => !/[\\/]/.test(n.name.split("@")[0]))?.file ?? null, [numbers]);
  const spec = detail?.sweep.sweep_spec;
  const written = useMemo(() => {
    if (spec?.written) return spec.written;
    // Sweeps started before the written values were stored: today's script.
    return Object.fromEntries(numbers.map((n) => [n.name, n.value]));
  }, [spec, numbers]);
  const analysis = detail?.analysis && "variants" in detail.analysis ? (detail.analysis as ScriptSweepAnalysis) : null;
  const fallback = useMemo(() => {
    if (!run.metrics || runIsVariant) return null;
    const curve = run.equity_series ? Object.values(run.equity_series.curves)[0] : undefined;
    return {
      label: `run #${run.run_number}`,
      metrics: run.metrics,
      equity: curve && run.equity_series ? { dates: run.equity_series.dates, values: curve } : null,
    };
  }, [run, runIsVariant]);

  const formOpen = showForm || jobs.length === 0;

  return (
    <div className="h-full overflow-auto p-3 space-y-3" data-testid="robustness-tab">
      <div className="flex flex-wrap items-center gap-2">
        <div className="text-tiny text-slate-300 font-medium">How much does the result depend on the numbers in the script?</div>
        <div className="flex-1" />
        {jobs.length > 0 && (
          <JobPicker jobs={jobs} value={selected} onChange={setSelected} label="Sweep" />
        )}
        {jobs.length > 0 && (
          <button type="button" onClick={() => setShowForm((v) => !v)} className="text-tiny text-slate-400 hover:text-slate-200 border border-slate-700 rounded px-2 py-0.5 cursor-pointer">
            {showForm ? "Hide new sweep" : "New sweep"}
          </button>
        )}
      </div>
      {formOpen && (
        <div className="rounded border border-slate-800 bg-slate-950 p-2">
          {numbersError ? (
            <div className="text-tiny text-negative" role="alert">Could not read the numbers in the script: {numbersError}</div>
          ) : numbers.length === 0 ? (
            <div className="text-tiny text-slate-500">No numbers found in the script.</div>
          ) : (
            <SweepForm numbers={numbers} scriptPath={scriptPath} busy={starting} error={startError} onStart={(r) => void start(r)}
              onJump={(n) => jumpToNumber(sessionId, n)} />
          )}
        </div>
      )}
      {detail && (running || !analysis) && (
        <JobProgressBar status={detail.sweep.status} progress={progress} noun="variant"
          onStop={running ? () => void useScriptJobStore.getState().cancel(sessionId, detail.sweep.id).catch(() => {}) : undefined} />
      )}
      {analysis && spec && (
        <SweepResults
          analysis={analysis}
          written={written}
          names={spec.numbers ?? Object.keys(analysis.variants[0]?.numbers ?? {})}
          mode={spec.mode}
          fallback={fallback}
          onOpenRun={(runId) => openRun(sessionId, runId)}
        />
      )}
    </div>
  );
}
