// Under the key numbers of a run that a later version corrected: what concerns it.

import { useCorrections } from "@/hooks/useCorrections";
import type { RunResult } from "@/types/run";

export default function OldResult({ run }: { run: RunResult }) {
  const found = useCorrections(run.session_id)[run.id];
  if (!found) return null;
  return (
    <div role="note" data-testid="old-result" className="mt-1 space-y-1 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1.5 text-tiny text-slate-200">
      <p>Made with {found.made_with ? `PhotonTest ${found.made_with}` : "an older PhotonTest"}. Corrected since, and this run uses it:</p>
      <ul className="text-slate-300">{found.said.map((line) => <li key={line}>{line}</li>)}</ul>
      <p>Press {run.kind === "rts_test" ? "Test" : "Run"} to see whether it changes. This result stays in the list of runs, and you can compare the two there.</p>
    </div>
  );
}
