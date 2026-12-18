// G4 Exposure: the exposure chart with its averages and maximum.

import ExposureChart from "./ExposureChart";
import type { ResultWindow } from "@/utils/resultPeriod";
import type { RunResult } from "@/types/run";

interface Props {
  run: RunResult;
  window?: ResultWindow | null;
}

export default function ExposureTab({ run, window }: Props) {
  return (
    <div className="h-full overflow-y-auto" data-testid="exposure-tab">
      <ExposureChart key={run.id} run={run} window={window} summary />
    </div>
  );
}
