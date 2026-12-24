import { fixed, formatMetric } from "@/utils/metricFormat";
import type { VersionRun } from "@/types/scriptHistory";

/** "12.3% per year · worst fall 8.1% · Sharpe 1.20" for a version's Test. */
export function runSummary(run: VersionRun): string {
  return [
    run.cagr != null && `${formatMetric("CAGR", run.cagr)} per year`,
    run.max_dd != null && `worst fall ${formatMetric("MaxDD", run.max_dd)}`,
    run.sharpe != null && `Sharpe ${fixed(run.sharpe, 2)}`,
  ].filter(Boolean).join(" · ");
}
