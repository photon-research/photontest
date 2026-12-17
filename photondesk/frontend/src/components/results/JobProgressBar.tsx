// Progress of a running script job, with a Stop button; a short line once it ended.

import type { JobProgress } from "@/stores/scriptJobStore";

interface Props {
  status: string;
  progress: JobProgress | null;
  noun: string;
  onStop?: () => void;
}

export default function JobProgressBar({ status, progress, noun, onStop }: Props) {
  const total = progress?.total ?? 0;
  const finished = (progress?.done ?? 0) + (progress?.failed ?? 0);
  const share = total ? Math.min(1, finished / total) : 0;
  const plural = (n: number) => `${n} ${noun}${n === 1 ? "" : "s"}`;
  return (
    <div className="flex items-center gap-2 text-tiny text-slate-400" role="status" data-testid="job-progress">
      <div className="h-1.5 w-48 rounded bg-slate-800 overflow-hidden" aria-hidden>
        <div className="h-full bg-accent transition-all" style={{ width: `${share * 100}%` }} />
      </div>
      <span>
        {status === "pending" ? "Waiting to start…" : `${finished} of ${plural(total)} finished`}
        {progress?.failed ? `, ${progress.failed} failed` : ""}
        {status === "cancelled" ? " (stopped)" : status === "interrupted" ? " (interrupted by a restart)" : ""}
      </span>
      {onStop && (
        <button type="button" onClick={onStop} className="text-slate-400 hover:text-negative border border-slate-700 rounded px-2 py-0.5 cursor-pointer">
          Stop
        </button>
      )}
    </div>
  );
}
