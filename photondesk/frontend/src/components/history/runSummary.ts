import { pctFromFraction, pctRaw } from "@/utils/metricFormat";
import type { VersionRun } from "@/types/scriptHistory";

/** "CAGR 12.30% · MaxDD 8.10% · Sharpe 1.20" for a version's Test. */
export function runSummary(run: VersionRun): string {
  return [
    run.cagr != null && `CAGR ${pctFromFraction(run.cagr)}`,
    run.max_dd != null && `MaxDD ${pctRaw(run.max_dd)}`,
    run.sharpe != null && `Sharpe ${run.sharpe.toFixed(2)}`,
  ].filter(Boolean).join(" · ");
}
