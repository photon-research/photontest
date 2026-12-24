// Signal: what happened after a formula of the script was high, or after its condition was true.

import { useEffect, useState } from "react";
import { getRunSource } from "@/api/runHistory";
import { useScriptReport } from "@/hooks/useScriptReport";
import { signalItems } from "@/utils/signalItems";
import ScriptReport from "./ScriptReport";
import type { RunResult } from "@/types/run";
import { aboutTime } from "@/utils/relativeTime";

export default function SignalPage({ run, sessionId }: { run: RunResult; sessionId: string }) {
  const report = useScriptReport(sessionId, run.id, "signal");
  const [items, setItems] = useState<string[]>([]);
  /** null: what the last report asked about. */
  const [picked, setPicked] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    // The run's own text, not the one being edited.
    getRunSource(run.id).then((s) => { if (live) setItems(signalItems(s.source_text ?? "")); }, () => {});
    return () => { live = false; };
  }, [run.id]);
  const item = picked ?? (report.job?.request.item as string | undefined) ?? "";
  const asked = report.job?.request.item ?? "";
  return (
    <div className="h-full overflow-y-auto" data-testid="signal-page">
      <ScriptReport
        report={report}
        // The same item again is a new report; another one may have an answer already.
        start={() => report.start({ ...(item ? { item } : {}), again: !!report.job && item === asked })}
        about={`What prices did after a formula of the script was high, or after its condition was true, next to the other symbols or days${run.duration_ms ? `. It takes ${aboutTime(run.duration_ms * 3)} here` : ""}.`}
      >
        <label className="inline-flex items-center gap-2 text-mini text-slate-400">
          Formula
          <select value={item} onChange={(e) => setPicked(e.target.value)} disabled={report.active}
            className="max-w-[260px] rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-slate-200 cursor-pointer">
            <option value="">first SetupScore, else EntrySetup</option>
            {items.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
        </label>
      </ScriptReport>
    </div>
  );
}
