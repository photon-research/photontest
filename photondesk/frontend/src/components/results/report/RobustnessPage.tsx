// Robustness: can a result be relied on? The questions about a script's run, then the tools that were here before.

import { useScriptReport } from "@/hooks/useScriptReport";
import Fold from "@/components/common/Fold";
import AnalysisTab from "../AnalysisTab";
import RobustnessTab from "../robustness/RobustnessTab";
import ScriptReport from "./ScriptReport";
import type { RunResult } from "@/types/run";
import { aboutTime } from "@/utils/relativeTime";

interface Props {
  run: RunResult;
  sessionId: string;
  engineOptions?: Record<string, unknown>;
  runIsVariant?: boolean;
  /** The part a link or a button named: "sweep", "analysis" or "walkforward". */
  part?: string | null;
}

/** About how many times the script runs: 50 nearby settings, the cost steps and the past's choice, two at a time. */
const RUNS_IN_TURN = 28;

function Questions({ run, sessionId }: { run: RunResult; sessionId: string }) {
  const report = useScriptReport(sessionId, run.id, "robust");
  return (
    <ScriptReport
      report={report}
      start={() => report.start({ again: !!report.job })}
      about={`Questions about this run, one line each: nearby settings, its numbers chosen by the past, the best five trades, its days drawn again, another day of the month, higher costs, the market, how much money fits. It runs the script up to about 60 more times${run.duration_ms ? `: ${aboutTime(run.duration_ms * RUNS_IN_TURN)} here` : ""}. Each line shows when it is ready.`}
    />
  );
}

export default function RobustnessPage({ run, sessionId, engineOptions, runIsVariant, part }: Props) {
  const script = !!run.kind?.startsWith("rts_");
  return (
    <div className="h-full overflow-y-auto" data-testid="robustness-page">
      {script
        ? <Questions run={run} sessionId={sessionId} />
        : <p className="p-3 text-tiny text-slate-400">These questions read scripts, and this is a portfolio. Monte Carlo and Walk-forward are below.</p>}
      {script && (
        <Fold title="Try your own values" about="sweep the numbers written in the script" open={part === "sweep"} testId="fold-sweep">
          <RobustnessTab run={run} sessionId={sessionId} engineOptions={engineOptions} runIsVariant={runIsVariant} />
        </Fold>
      )}
      {!script && (
        <Fold title="Monte Carlo" about="this run's trades or returns, shuffled or drawn again; saved results stay here" open={part === "analysis"} testId="fold-montecarlo">
          <AnalysisTab run={run} section="mc" />
        </Fold>
      )}
      {!script && (
        <Fold title="Walk-forward" about="the same rules on later periods, or optimized again for each; saved results stay here" open={part === "walkforward"} testId="fold-walkforward">
          <AnalysisTab run={run} section="wf" />
        </Fold>
      )}
    </div>
  );
}
