import { useState, useEffect } from "react";
import { useAnalysisStore } from "@/stores/analysisStore";
import MCConfidenceBandChart from "./MCConfidenceBandChart";
import MCHistogramChart from "./MCHistogramChart";
import MCSummaryTable from "./MCSummaryTable";
import WFEquityChart from "./WFEquityChart";
import WFWindowsTable from "./WFWindowsTable";
import WFEfficiencyCard from "./WFEfficiencyCard";
import type { RunResult } from "@/types/run";
import type { MCMethod } from "@/types/analysis";
import TabBar from "@/components/common/TabBar";
import { Segmented } from "@/components/compare/WorkbenchCharts";

interface Props {
  run: RunResult;
}

type Section = "mc" | "wf";
const SECTIONS: readonly Section[] = ["mc", "wf"];
/** The one walk-forward entry: fixed parameters (rolling OOS) or re-optimised per window (WFO). */
type WalkForwardMode = "fixed" | "reoptimize";

export default function AnalysisTab({ run }: Props) {
  const [section, setSection] = useState<Section>("mc");
  const [wfMode, setWfMode] = useState<WalkForwardMode>("fixed");
  const [mcMethod, setMcMethod] = useState<MCMethod>("trade_shuffle");
  const [mcN, setMcN] = useState(1000);
  const [mcSeed, setMcSeed] = useState(0);
  const [mcBlockSize, setMcBlockSize] = useState("");
  const [wfIS, setWfIS] = useState(252);
  const [wfOOS, setWfOOS] = useState(63);
  const [wfStep, setWfStep] = useState(63);

  const {
    mcResult, mcLoading, mcError,
    wfResult, wfLoading, wfError,
    runMonteCarlo, runWalkForward, loadJobs, loadExistingResult, clear,
  } = useAnalysisStore();

  useEffect(() => {
    let cancelled = false;
    (async () => {
      const jobs = await loadJobs(run.session_id, run.id);
      if (cancelled || !jobs) return;
      // Load cached completed results so the user sees them without re-running.
      for (const job of jobs) {
        if (job.status === "completed") {
          await loadExistingResult(run.session_id, run.id, job);
          if (cancelled) return;
        }
      }
    })();
    // Don't clear on unmount — preserves the cache so revisiting doesn't re-run.
    return () => {
      cancelled = true;
    };
  }, [run.id]);

  const handleRunMC = () => {
    runMonteCarlo(run.session_id, run.id, {
      method: mcMethod,
      nSimulations: mcN,
      seed: mcSeed,
      ...(mcMethod === "block_bootstrap" && mcBlockSize
        ? { blockSize: Number(mcBlockSize) }
        : {}),
    });
  };

  const handleRunWF = () => {
    runWalkForward(run.session_id, run.id, wfIS, wfOOS, wfStep);
  };

  // X17: a result whose run_id doesn't match the displayed run was computed
  // against a different (older) backtest — mark it stale so the user knows the
  // numbers below don't reflect this run, and prompts a re-run.
  const mcStale = !!mcResult?.run_id && mcResult.run_id !== run.id;
  const wfStale = !!wfResult?.run_id && wfResult.run_id !== run.id;

  return (
    <div className="h-full overflow-y-auto p-3">
      <TabBar
        tabs={run.kind?.startsWith("rts_") ? SECTIONS.slice(0, 1) : SECTIONS}
        value={section}
        onChange={setSection}
        ariaLabel="Analysis"
        label={(s) => (s === "mc" ? "Monte Carlo" : "Walk-forward")}
        className="mb-3 border-b border-slate-800"
      />

      {/* Monte Carlo section */}
      {section === "mc" && (
        <div className="space-y-4">
          {/* Config bar */}
          <div className="flex items-center gap-3 flex-wrap">
            <select
              aria-label="Monte Carlo method"
              value={mcMethod}
              onChange={(e) => setMcMethod(e.target.value as MCMethod)}
              className="bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
            >
              <option value="trade_shuffle">Trade Shuffle</option>
              <option value="returns_bootstrap">Returns Bootstrap</option>
              <option value="block_bootstrap">Block Bootstrap</option>
            </select>
            <label className="text-tiny text-slate-500">
              N:
              <input
                type="number"
                value={mcN}
                onChange={(e) => setMcN(Number(e.target.value))}
                min={1}
                max={10000}
                className="ml-1 w-20 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
              />
            </label>
            <label className="text-tiny text-slate-500">
              Seed:
              <input
                aria-label="Seed"
                type="number"
                value={mcSeed}
                onChange={(e) => setMcSeed(Number(e.target.value))}
                min={0}
                className="ml-1 w-24 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
              />
            </label>
            {mcMethod === "block_bootstrap" && (
              <label className="text-tiny text-slate-500">
                Block size:
                <input
                  aria-label="Block size"
                  type="number"
                  value={mcBlockSize}
                  onChange={(e) => setMcBlockSize(e.target.value)}
                  min={1}
                  placeholder="auto"
                  className="ml-1 w-20 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
                />
              </label>
            )}
            <button
              onClick={handleRunMC}
              disabled={mcLoading}
              className="px-3 py-1 text-tiny font-medium bg-indigo-600 hover:bg-indigo-500 text-white rounded disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed"
            >
              {mcLoading ? `Running (${mcResult?.progress ?? 0}%)...` : "Run Monte Carlo"}
            </button>
          </div>

          {mcError && (
            <div className="text-tiny text-red-400 bg-red-400/10 rounded px-2 py-1">
              {mcError}
            </div>
          )}

          {mcStale && (
            <div className="text-tiny text-amber-400 bg-amber-400/10 rounded px-2 py-1">
              These Monte Carlo results are stale — they were computed for an earlier run. Re-run Monte Carlo to refresh.
            </div>
          )}

          {/* MC Results */}
          {mcResult?.status === "completed" && (
            <>
              <div className="text-mini text-slate-500">
                Simulations: {mcResult.n_simulations.toLocaleString()}
                {mcResult.n_simulations < mcN && (
                  <> (fewer than the {mcN.toLocaleString()} asked for: this run has too many trades for more within the server's Monte Carlo limit)</>
                )}
              </div>
              <MCConfidenceBandChart
                percentileCurves={mcResult.percentile_curves}
                originalCurve={mcResult.original_curve}
                xLabel={mcResult.method === "trade_shuffle" ? "Trade #" : "Bar #"}
              />
              {mcResult.sample_kind && (
                <div className="text-mini text-slate-500">
                  Sample: <span className="text-slate-300">{mcResult.sample_kind}</span>
                  {mcResult.transformation ? ` · ${mcResult.transformation.replaceAll("_", " ")}` : ""}
                </div>
              )}
              {mcResult.risk_of_ruin && (
                <div className="rounded border border-slate-800 bg-slate-900/40 p-3">
                  <div className="text-tiny font-medium text-slate-300 mb-2">
                    Path-risk diagnostics
                  </div>
                  <div className="flex flex-wrap gap-5 text-tiny text-slate-400">
                    {Object.entries(mcResult.risk_of_ruin).map(([threshold, probability]) => (
                      <div key={threshold}>
                        Drawdown ≥ {(Number(threshold) * 100).toFixed(0)}%: {" "}
                        <span className="text-slate-200">{(probability * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                    {mcResult.lag1_autocorr_mean !== undefined && (
                      <div>
                        Mean lag-1 autocorrelation: {" "}
                        <span className="text-slate-200">
                          {mcResult.lag1_autocorr_mean.toFixed(3)}
                        </span>
                      </div>
                    )}
                  </div>
                  {mcResult.core_method && (
                    <div className="mt-2 text-mini text-slate-500">{mcResult.core_method}</div>
                  )}
                </div>
              )}
              {mcResult.metric_distributions && mcResult.original_rank && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {Object.keys(mcResult.metric_distributions).map((metric) => (
                    <MCHistogramChart
                      key={metric}
                      values={mcResult.metric_distributions![metric] ?? []}
                      originalValue={mcResult.original_rank![metric]?.value ?? 0}
                      originalPercentile={mcResult.original_rank![metric]?.percentile ?? 0}
                      metricName={{ max_dd: "Max DD", final_return: "Final return" }[metric] ?? metric}
                      format={(v) =>
                        metric === "max_dd" || metric === "final_return"
                          ? `${(v * 100).toFixed(1)}%`
                          : v.toFixed(2)
                      }
                    />
                  ))}
                </div>
              )}
              <MCSummaryTable
                summaryStats={mcResult.summary_stats}
                originalRank={mcResult.original_rank}
              />
            </>
          )}
        </div>
      )}

      {/* Rolling OOS Test section */}
      {section === "wf" && (
        <div className="space-y-4">
          <div className="flex items-center gap-2">
            <Segmented
              ariaLabel="Walk-forward mode"
              options={["fixed", "reoptimize"] as WalkForwardMode[]}
              value={wfMode}
              onChange={setWfMode}
              label={(m) => (m === "fixed" ? "Fixed parameters (rolling OOS)" : "Re-optimize each window (WFO)")}
            />
          </div>
          {wfMode === "reoptimize" ? (
            <div className="space-y-2 text-tiny text-slate-400 bg-slate-800/40 border border-slate-700 rounded px-2 py-2">
              <p>
                A true walk-forward re-fits the parameters on each in-sample window and
                tests them on the next out-of-sample window. It runs in the optimizer.
              </p>
              <button
                type="button"
                onClick={() => window.dispatchEvent(new CustomEvent("photondesk:new-optimization", {
                  detail: { sessionId: run.session_id, runMode: "walk_forward" },
                }))}
                className="px-3 py-1 text-tiny font-medium bg-indigo-600 hover:bg-indigo-500 text-white rounded cursor-pointer"
              >
                Set up walk-forward optimization
              </button>
            </div>
          ) : (
          <>
          {/* Honesty banner: this re-runs the SAME fixed parameters out-of-sample
              — it is not a true walk-forward optimization (no per-window re-fit). */}
          <div className="text-tiny text-slate-400 bg-slate-800/40 border border-slate-700 rounded px-2 py-1.5">
            This re-runs fixed parameters out-of-sample. For a true walk-forward
            optimization, pick "Re-optimize each window".
          </div>

          {/* Config bar */}
          <div className="flex items-center gap-3 flex-wrap">
            <label className="text-tiny text-slate-500">
              IS bars:
              <input
                type="number"
                value={wfIS}
                onChange={(e) => setWfIS(Number(e.target.value))}
                min={20}
                className="ml-1 w-16 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
              />
            </label>
            <label className="text-tiny text-slate-500">
              OOS bars:
              <input
                type="number"
                value={wfOOS}
                onChange={(e) => setWfOOS(Number(e.target.value))}
                min={5}
                className="ml-1 w-16 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
              />
            </label>
            <label className="text-tiny text-slate-500">
              Step:
              <input
                type="number"
                value={wfStep}
                onChange={(e) => setWfStep(Number(e.target.value))}
                min={1}
                className="ml-1 w-16 bg-slate-800 text-slate-300 text-tiny px-2 py-1 rounded border border-slate-700"
              />
            </label>
            <button
              onClick={handleRunWF}
              disabled={wfLoading}
              className="px-3 py-1 text-tiny font-medium bg-indigo-600 hover:bg-indigo-500 text-white rounded disabled:opacity-50 cursor-pointer disabled:cursor-not-allowed"
            >
              {wfLoading ? `Running (${wfResult?.progress ?? 0}%)...` : "Run Rolling OOS Test"}
            </button>
          </div>

          {wfError && (
            <div className="text-tiny text-red-400 bg-red-400/10 rounded px-2 py-1">
              {wfError}
            </div>
          )}

          {wfStale && (
            <div className="text-tiny text-amber-400 bg-amber-400/10 rounded px-2 py-1">
              These Rolling OOS results are stale — they were computed for an earlier run. Re-run the Rolling OOS Test to refresh.
            </div>
          )}

          {/* WF Results. "incomplete" means some windows failed: show what ran
              plus each failed window's error. */}
          {wfResult?.status === "incomplete" && (() => {
            const failed = (wfResult.windows ?? []).filter((w) => w.status === "error");
            return (
              <div className="text-tiny text-amber-400 bg-amber-400/10 rounded px-2 py-1">
                <div>
                  Incomplete: {failed.length} of {wfResult.windows?.length ?? 0} windows failed. Efficiency ratios need every window.
                </div>
                {failed.map((w) => (
                  <div key={w.window_number}>Window {w.window_number}: {w.error ?? "failed"}</div>
                ))}
              </div>
            );
          })()}
          {(wfResult?.status === "completed" || wfResult?.status === "incomplete") && (
            <>
              <WFEquityChart
                oosEquity={wfResult.oos_equity}
                fullSampleEquity={wfResult.full_sample_equity}
                windows={wfResult.windows ?? []}
              />
              <WFEfficiencyCard efficiencyRatios={wfResult.efficiency_ratios} />
              <WFWindowsTable windows={wfResult.windows ?? []} />
            </>
          )}
          </>
          )}
        </div>
      )}
    </div>
  );
}
