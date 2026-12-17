import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { diffRuns, type RunDiff } from "@/api/runs";
import RunDiffView from "@/components/compare/RunDiffView";
import KeyMetricDeltas from "./KeyMetricDeltas";

interface Props {
  sessionId: string;
  /** The run that just finished. */
  currentRunId: string;
  /** The previous completed run to diff against (null when there is no prior run). */
  previousRunId: string | null;
  onClose: () => void;
}

// X16 + X26 — iteration-feedback panel. After a rerun completes, surface the
// difference between the new run and the previous completed run right inside the
// session as ONE inline view: the signature key-metric headline ("Sharpe
// 0.87 → 1.05", X9/X26) on top, then the config delta + collapsible full metric
// delta (X16), reusing the same diff endpoint + RunDiffView the Compare tab
// uses. Self-dismissing on fetch failure so a flaky diff never wedges a stale
// banner over the results.
export default function RunRerunDiff({ sessionId, currentRunId, previousRunId, onClose }: Props) {
  const [diff, setDiff] = useState<RunDiff | null>(null);
  const [loading, setLoading] = useState(false);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!previousRunId) return;
    let cancelled = false;
    setLoading(true);
    setFailed(false);
    diffRuns(sessionId, previousRunId, currentRunId)
      .then((result) => {
        if (cancelled) return;
        setDiff(result);
      })
      .catch(() => {
        if (cancelled) return;
        setFailed(true);
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, previousRunId, currentRunId]);

  if (!previousRunId || failed) return null;

  return (
    <div data-testid="run-rerun-diff" className="border-t border-slate-800 bg-slate-950">
      <div className="flex items-center justify-between px-3 py-1.5">
        <span className="text-tiny font-semibold text-slate-400">
          Changes since previous run
          {diff ? ` (#${diff.run_a_number} → #${diff.run_b_number})` : ""}
        </span>
        <button
          type="button"
          onClick={onClose}
          aria-label="Dismiss run diff"
          className="text-slate-500 hover:text-slate-300 cursor-pointer"
        >
          <X size={13} />
        </button>
      </div>
      {/* X26: signature key-metric headline ("you changed entry → Sharpe up"). */}
      <KeyMetricDeltas diff={diff} />
      <RunDiffView diff={diff} loading={loading} />
    </div>
  );
}
