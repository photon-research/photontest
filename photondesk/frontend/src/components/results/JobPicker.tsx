// A picker for earlier script jobs (sweeps or alone runs) of a session.

import type { SweepSummary } from "@/types/sweep";
import { relativeTime } from "@/utils/relativeTime";

interface Props {
  jobs: SweepSummary[];
  value: string | null;
  onChange: (id: string) => void;
  label: string;
}

const STATUS: Record<string, string> = {
  pending: "waiting", running: "running", completed: "done", partial: "done, some failed",
  failed: "failed", cancelled: "stopped", interrupted: "interrupted",
};

export function jobText(job: SweepSummary): string {
  const count = `${job.completed_runs}${job.failed_runs ? `+${job.failed_runs}` : ""}/${job.total_runs}`;
  return `${relativeTime(job.created_at)} · ${count} · ${STATUS[job.status] ?? job.status}`;
}

export default function JobPicker({ jobs, value, onChange, label }: Props) {
  return (
    <label className="flex items-center gap-1 text-tiny text-slate-400">
      {label}
      <select
        value={value ?? ""}
        onChange={(e) => onChange(e.target.value)}
        aria-label={`Earlier ${label.toLowerCase()}s`}
        className="bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-tiny text-slate-200"
      >
        {jobs.map((j) => <option key={j.id} value={j.id}>{jobText(j)}</option>)}
      </select>
    </label>
  );
}
