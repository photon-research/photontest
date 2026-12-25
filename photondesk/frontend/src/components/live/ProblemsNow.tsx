// What is wrong with a book now: one line for Today, and the list with what PhotonLive does and what the person does.

import type { LiveNow, Problem } from "@/hooks/useLiveNow";

/** The Problems tab with its number. */
export function ProblemsLabel({ problems }: { problems: Problem[] | null }) {
  if (!problems?.length) return <>Problems</>;
  return <span className={problems[0].red ? "font-semibold text-red-400" : "text-amber-300"}>Problems {problems.length}</span>;
}

/** Today's first line: the day below can be OK while something is wrong now. */
export function NowLine({ now, onOpen }: { now: LiveNow; onOpen: () => void }) {
  if (now.error) return <p role="status" className="text-snug text-amber-300">Now: not known, PhotonLive gave no answer.</p>;
  if (!now.problems) return null;
  const [first, ...more] = now.problems;
  if (!first) return now.liveState?.state === "active" ? <p className="text-snug text-slate-300">Now: no problem.</p> : null;
  return (
    <p role="alert" className={`text-snug ${first.red ? "font-semibold text-red-300" : "text-amber-300"}`}>
      Now: {first.text}{more.length > 0 && `, and ${more.length} more`}.{" "}
      {now.liveState?.undecided_todo && `${now.liveState.undecided_todo} `}
      <button type="button" onClick={onOpen} className="min-h-6 font-normal text-indigo-300 underline hover:text-indigo-200 cursor-pointer">See Problems</button>
    </p>
  );
}

export function ProblemsNow({ now }: { now: LiveNow }) {
  if (now.error) {
    return (
      <div role="alert" className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-tiny text-amber-200">
        What is wrong now is not known: {now.error}
      </div>
    );
  }
  if (!now.problems) return <div className="text-mini text-slate-500">Loading...</div>;
  if (now.problems.length === 0) {
    return now.liveState?.state === "active" ? <p className="text-tiny text-slate-300">No problem now.</p> : null;
  }
  return (
    <ul aria-label="Problems now" className="space-y-2">
      {now.problems.map((p) => (
        <li key={p.code ?? p.text} title={p.code}
          className={`rounded border p-2 text-tiny ${p.red ? "border-red-500/30 bg-red-500/10" : "border-amber-500/30 bg-amber-500/10"}`}>
          <div className={`font-semibold first-letter:uppercase ${p.red ? "text-red-200" : "text-amber-200"}`}>{p.text}</div>
          {p.does && <div className="text-slate-300"><span className="text-slate-400">PhotonLive:</span> {p.does[0].toUpperCase() + p.does.slice(1)}</div>}
          {p.todo && <div className="text-slate-300"><span className="text-slate-400">You:</span> {p.todo}</div>}
        </li>
      ))}
    </ul>
  );
}
