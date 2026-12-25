// What a check of a deployment says: everything that keeps it from starting, or what a script would trade.

import type { DeploymentCheck } from "@/types/live";

export function Problems({ rows, link }: {
  rows: DeploymentCheck["problems"];
  /** For a script, not a deployment somebody wrote: only its files are places, and a click may open one. */
  link?: (where: string) => (() => void) | undefined;
}) {
  return (
    <ol data-live-page className="mb-3 space-y-2 text-mini" data-testid="check-problems">{/* its pale reds are readable on a light theme too */}
      {rows.map(({ where, problem, fix }) => {
        const open = link?.(where);
        return (
          <li key={`${where} ${problem}`} className="rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-red-100">
            <div>{problem}</div>
            <div className="text-slate-300">{fix}</div>
            {open
              ? <button type="button" onClick={open} className="text-indigo-300 underline hover:text-indigo-200 cursor-pointer">{where}</button>
              : (!link || /\.rts/i.test(where)) && <div className="text-slate-500">{where}</div>}
          </li>
        );
      })}
    </ol>
  );
}

export function ScriptTrades({ check }: { check: DeploymentCheck }) {
  return (
    <div className="mb-3 max-h-72 space-y-1 overflow-y-auto text-mini text-slate-300" data-testid="script-trades">
      {check.script?.changes && <pre className="mb-2 whitespace-pre-wrap rounded bg-slate-900 px-2 py-1 text-slate-100">{check.script.changes.join("\n")}</pre>}
      {Object.entries(check.script?.trades ?? {}).map(([name, symbols]) => (
        <div key={name}><span className="font-semibold text-slate-100">{name}</span> may buy: {symbols.join(", ")}</div>
      ))}
      {check.warnings.map((text) => <div key={text} className="text-amber-200">{text}</div>)}
      {check.script?.notes?.map((text) => <div key={text}>{text}</div>)}
    </div>
  );
}
