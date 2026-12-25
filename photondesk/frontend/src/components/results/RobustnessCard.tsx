import { useEffect, useState } from "react";
import { fixed } from "@/utils/metricFormat";
import { getMonteCarlo, getWalkForward, listAnalysisJobs } from "@/api/analysis";
import { listOptimizations } from "@/api/optimize";
import type { MonteCarloResult, WalkForwardResult } from "@/types/analysis";
import type { OptimizationOut } from "@/types/optimize";
import type { RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  onOpenAnalysis?: () => void;
  onOpenOptimize?: () => void;
  /** An RTS script's own sweeps (the Robustness tab). */
  onOpenSweeps?: () => void;
}

const VERDICT_TONE: Record<string, string> = {
  robust: "green",
  borderline: "amber",
  suspect: "amber",
  fragile: "red",
  overfit: "red",
};

const TONE_CLASS: Record<string, string> = {
  green: "text-green-400 border-green-500/30 bg-green-500/10",
  amber: "text-amber-400 border-amber-500/30 bg-amber-500/10",
  red: "text-red-400 border-red-500/30 bg-red-500/10",
};

function ordinal(value: number): string {
  const rounded = Math.round(value);
  const mod100 = rounded % 100;
  const suffix = mod100 >= 11 && mod100 <= 13
    ? "th"
    : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[rounded % 10] ?? "th";
  return `${rounded}${suffix}`;
}

/** `action` is omitted when the run cannot have it (an authored RTS run has no portfolio config). */
function Missing({ action, onClick }: { action?: string; onClick?: () => void }) {
  return (
    <div className="mt-1">
      <div className="text-tiny text-slate-500">Not computed</div>
      {action && (
        <button type="button" onClick={onClick} className="text-mini text-indigo-400 hover:text-indigo-300">
          {action}
        </button>
      )}
    </div>
  );
}

/** Monte Carlo, walk-forward and overfit results of a run; shown only once one of them exists. */
export default function RobustnessCard({ run, onOpenAnalysis, onOpenOptimize, onOpenSweeps }: Props) {
  const rts = !!run.kind?.startsWith("rts_");
  const [loaded, setLoaded] = useState(false);
  const [mc, setMc] = useState<MonteCarloResult | null>(null);
  const [wf, setWf] = useState<WalkForwardResult | null>(null);
  const [optimization, setOptimization] = useState<OptimizationOut | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoaded(false);
    setMc(null);
    setWf(null);
    setOptimization(null);

    void (async () => {
      const [jobs, optimizations] = await Promise.all([
        listAnalysisJobs(run.session_id, run.id).catch(() => []),
        listOptimizations(run.session_id).catch(() => []),
      ]);
      const opt = run.optimization_id
        ? optimizations.find((candidate) => candidate.id === run.optimization_id) ?? null
        : null;
      const mcJob = jobs.find((job) => job.type === "monte_carlo" && job.status === "completed");
      const wfJob = jobs.find((job) => job.type === "walk_forward" && job.status === "completed");
      const [mcResult, wfResult] = await Promise.all([
        mcJob ? getMonteCarlo(run.session_id, run.id, mcJob.job_id).catch(() => null) : Promise.resolve(null),
        wfJob ? getWalkForward(run.session_id, run.id, wfJob.job_id).catch(() => null) : Promise.resolve(null),
      ]);
      if (!cancelled) {
        setMc(mcResult);
        setWf(wfResult);
        setOptimization(opt);
        setLoaded(true);
      }
    })();

    return () => { cancelled = true; };
  }, [run.id, run.session_id, run.optimization_id]);

  const finalReturnRank = mc?.original_rank?.final_return?.percentile;
  const ruin = mc?.risk_of_ruin ? Object.entries(mc.risk_of_ruin) : [];
  const fixedEfficiency = wf?.efficiency_ratios ? Object.entries(wf.efficiency_ratios) : [];
  const wfoEfficiency = optimization?.wfo?.wfe_mean;
  const hasGate = optimization?.overfit != null;
  const verdict = optimization?.overfit?.verdict;
  const verdictKey = verdict?.toLowerCase() ?? "";
  const verdictTone = optimization?.overfit?.scope === "oos"
    ? (VERDICT_TONE[verdictKey] ?? "amber")
    : "amber";

  // Nothing computed (or still looking): no card, so the key numbers lead.
  if (!loaded || (!mc && wfoEfficiency == null && fixedEfficiency.length === 0 && !hasGate)) return null;

  return (
    <section className="mx-3 mt-2 rounded-md border border-slate-800 bg-slate-900/40 p-2.5" data-testid="robustness-card">
      <div className="flex items-center gap-2">
        <h2 className="text-tiny font-semibold uppercase tracking-wider text-slate-400">Robustness checks</h2>
        {onOpenSweeps && (
          <button type="button" onClick={onOpenSweeps} className="ml-auto text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer" data-testid="robustness-open-sweeps">
            Sweeps of this script
          </button>
        )}
      </div>
      <div className="mt-1.5 grid grid-cols-1 md:grid-cols-3 gap-2">
        <div className="rounded border border-slate-800 bg-slate-950/30 px-2.5 py-2">
          <div className="text-mini font-medium text-slate-400">Monte Carlo</div>
          {mc ? (
            <div className="mt-1 text-mini text-slate-300 space-y-0.5">
              <div>{finalReturnRank === undefined ? "Final return rank unavailable" : `${ordinal(finalReturnRank)} percentile`}</div>
              {ruin.length > 0
                ? ruin.map(([threshold, probability]) => (
                    <div key={threshold}>{fixed(Number(threshold) * 100, 0)}% DD: {fixed(probability * 100, 1)}%</div>
                  ))
                : <div className="text-slate-500">Risk of ruin unavailable</div>}
            </div>
          ) : <Missing action={rts ? undefined : "Run Monte Carlo"} onClick={onOpenAnalysis} />}
        </div>

        <div className="rounded border border-slate-800 bg-slate-950/30 px-2.5 py-2">
          <div className="text-mini font-medium text-slate-400">OOS efficiency</div>
          {wfoEfficiency != null || fixedEfficiency.length > 0 ? (
            <div className="mt-1 text-mini text-slate-300 space-y-0.5">
              {wfoEfficiency != null && <div>WFO mean: {fixed(wfoEfficiency, 2)}</div>}
              {fixedEfficiency.map(([metric, value]) => (
                <div key={metric}>{metric}: {fixed(value * 100, 1)}%</div>
              ))}
            </div>
          ) : <Missing action={rts ? undefined : "Run walk-forward"} onClick={onOpenAnalysis} />}
        </div>

        <div className="rounded border border-slate-800 bg-slate-950/30 px-2.5 py-2">
          <div className="text-mini font-medium text-slate-400">Overfit gate</div>
          {hasGate ? (
            <span
              className={`mt-1 inline-block rounded border px-2 py-0.5 text-mini font-semibold ${TONE_CLASS[verdictTone]}`}
              data-testid="robustness-overfit-verdict"
            >
              {verdict || "Unknown"}
            </span>
          ) : <Missing action={rts ? undefined : "Open Optimize"} onClick={onOpenOptimize} />}
        </div>
      </div>
    </section>
  );
}
