// Two versions of a script side by side: the numbers that changed, both
// versions' latest Tests as stat cards, and the line diff.

import LineDiffView from "@/components/common/LineDiffView";
import StatCards from "@/components/results/StatCards";
import type { VersionCompare, VersionRunCards } from "@/types/scriptHistory";

const fmt = (v: number | null) => (v == null ? "—" : String(v));

function RunColumn({ label, run }: { label: string; run: VersionRunCards | null }) {
  return (
    <div className="min-w-0 flex-1 rounded border border-slate-800" data-testid="compare-run">
      <div className="px-2 py-1 text-mini text-slate-400 border-b border-slate-800">
        {label}{run ? ` · run #${run.run_number}` : ""}
      </div>
      {run ? (
        <div className="@container p-1.5"><StatCards metrics={run.metrics} metricStates={run.metric_states ?? undefined} /></div>
      ) : (
        <div className="px-2 py-3 text-mini text-slate-500">No Test of this version yet.</div>
      )}
    </div>
  );
}

export default function VersionCompareView({ compare }: { compare: VersionCompare }) {
  const { a, b, numbers } = compare;
  return (
    <div className="flex flex-col gap-3" data-testid="version-compare">
      <div className="text-tiny text-slate-300">
        Version {a.number} → version {b.number}
        <span className="ml-2 text-emerald-400">+{compare.added}</span>
        <span className="ml-1 text-red-400">−{compare.removed}</span>
      </div>

      <section>
        <h4 className="text-mini font-semibold uppercase tracking-wide text-slate-500 mb-1">Changed numbers</h4>
        {compare.numbers_error ? (
          <div className="text-mini text-amber-400">{compare.numbers_error}</div>
        ) : !numbers || numbers.length === 0 ? (
          <div className="text-mini text-slate-500">No script number changed.</div>
        ) : (
          <table className="text-mini" data-testid="changed-numbers">
            <thead>
              <tr className="text-slate-500 text-left">
                <th className="pr-4 font-normal">Number</th>
                <th className="pr-4 font-normal text-right">v{a.number}</th>
                <th className="font-normal text-right">v{b.number}</th>
              </tr>
            </thead>
            <tbody>
              {numbers.map((n) => (
                <tr key={n.name} className="text-slate-200">
                  <td className="pr-4 font-mono">{n.name}</td>
                  <td className="pr-4 text-right tabular-nums">{fmt(n.a)}</td>
                  <td className="text-right tabular-nums">{fmt(n.b)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>

      <section className="flex flex-col gap-2 md:flex-row">
        <RunColumn label={`Version ${a.number}`} run={compare.run_a} />
        <RunColumn label={`Version ${b.number}`} run={compare.run_b} />
      </section>

      <section>
        <h4 className="text-mini font-semibold uppercase tracking-wide text-slate-500 mb-1">Script</h4>
        {compare.lines.length ? <LineDiffView lines={compare.lines} /> : <div className="text-mini text-slate-500">Same text.</div>}
      </section>
    </div>
  );
}
