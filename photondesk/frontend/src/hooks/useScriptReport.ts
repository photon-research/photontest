// A report of one saved script run: the last one there is, how to start or cancel it, and its answers as they get ready.

import { useCallback, useEffect, useState } from "react";
import { cancelReport, getReport, startReport, type ReportKind, type ScriptReportJob } from "@/api/scriptReports";
import { errorText } from "@/utils/libraryFiles";

const POLL_MS = 1000;
export const isActive = (job: ScriptReportJob | null | undefined) => job?.status === "pending" || job?.status === "running";

export function useScriptReport(sessionId: string, runId: string, kind: ReportKind) {
  /** undefined: not asked yet; null: there is none. */
  const [job, setJob] = useState<ScriptReportJob | null | undefined>(undefined);
  const [error, setError] = useState<string | null>(null);
  const active = isActive(job);

  useEffect(() => {
    let live = true;
    setJob(undefined);
    setError(null);
    getReport(sessionId, runId, kind).then((found) => { if (live) setJob(found); }, (e) => { if (live) setError(errorText(e)); });
    return () => { live = false; };
  }, [sessionId, runId, kind]);

  useEffect(() => {
    if (!active) return;
    let live = true;
    // A missed answer is asked for again: the job goes on without the page.
    const timer = setTimeout(() => {
      getReport(sessionId, runId, kind).then((found) => { if (live) setJob(found); }, () => { if (live) setJob((j) => j && { ...j }); });
    }, POLL_MS);
    return () => { live = false; clearTimeout(timer); };
  }, [job, active, sessionId, runId, kind]);

  const act = useCallback((work: Promise<unknown>) => {
    setError(null);
    work.then(() => getReport(sessionId, runId, kind)).then(setJob, (e) => setError(errorText(e)));
  }, [sessionId, runId, kind]);

  return {
    job, error, active,
    start: (body: { item?: string; again?: boolean } = {}) => act(startReport(sessionId, runId, kind, body)),
    cancel: () => act(cancelReport(sessionId, runId, kind)),
  };
}
