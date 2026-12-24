// Periods: when does it work? The years, the months, the falls, how trades and returns were spread, then the moving
// windows, which are read only when opened.

import { useEffect, useRef } from "react";
import Fold from "@/components/common/Fold";
import DrawdownStatsTable from "./DrawdownStatsTable";
import MonthlyHeatmap from "./MonthlyHeatmap";
import PeriodsTab from "./PeriodsTab";
import ReturnSpread from "./ReturnSpread";
import RollingTab from "./RollingTab";
import { useFalls } from "@/hooks/useFalls";
import type { ResultPeriod, ResultWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

interface Props {
  /** The run with the benchmark that shows. */
  run: RunResult;
  window: ResultWindow | null;
  period: ResultPeriod;
  onPick: (period: ResultPeriod) => void;
  /** The part an old link named: "monthly", "charts" or "rolling". */
  part?: string | null;
}

export default function PeriodsView({ run, window: win, period, onPick, part }: Props) {
  const months = useRef<HTMLElement>(null);
  useEffect(() => {
    if (part && part !== "rolling") months.current?.scrollIntoView?.({ block: "start" });
  }, [part]);
  const { stats, pick } = useFalls(run.equity_series, win, ([start, end]) => onPick({ kind: "custom", start, end }));
  return (
    <div className="h-full overflow-y-auto" data-testid="periods-view">
      <PeriodsTab run={run} period={period} onPick={onPick} />
      {run.equity_series && win && (
        <>
          <section ref={months} className="border-t border-slate-800"><MonthlyHeatmap equitySeries={run.equity_series} window={win} /></section>
          <div className="border-t border-slate-800"><DrawdownStatsTable stats={stats} onPick={pick} /></div>
          <ReturnSpread equitySeries={run.equity_series} trades={run.trades} window={win} />
          <Fold title="Moving windows" about="fall, Sharpe and return of the last 3, 6 and 12 months; results of the last 20, 50 and 100 trades" open={part === "rolling"} testId="moving-windows">
            <RollingTab equitySeries={run.equity_series} trades={run.trades} window={win} />
          </Fold>
        </>
      )}
    </div>
  );
}
