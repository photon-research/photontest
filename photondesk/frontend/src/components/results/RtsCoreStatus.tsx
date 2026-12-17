import type { RunResult } from "@/types/run";

export default function RtsCoreStatus({ run }: { run: RunResult }) {
  if (!run.kind?.startsWith("rts_")) return null;
  return (
    <div className="px-3 py-1 text-mini text-slate-400 border-b border-slate-800" data-testid="rts-core-result">
      Core: {run.rts?.core_path ?? "python"}
      {run.rts?.core_fallback?.reason && <span className="text-amber-300"> · Fallback: {run.rts.core_fallback.reason}</span>}
    </div>
  );
}
