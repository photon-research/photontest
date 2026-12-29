// Facts under a script run's key numbers: what is simulated history, how much was tried, which days are set aside, how much hangs on five
// trades, and what trading cost. The sentence about the tries is the backend's own.

import { useContext, useEffect, useState } from "react";
import { getDaysAside, getFollow, setDaysAside, startFollow, type DaysAside, type Follow } from "@/api/scriptReports";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { errorText } from "@/utils/libraryFiles";
import { money } from "@/utils/metricFormat";
import { RecordContext } from "./RecordBox";
import type { RunResult } from "@/types/run";

const LINK = "text-indigo-300 hover:underline cursor-pointer";

/** The first of the last twelve months before `last` ("2026-12-21" gives "2025-12-22"). */
export function yearBefore(last: string): string {
  const day = new Date(`${last.slice(0, 10)}T00:00:00Z`);
  day.setUTCFullYear(day.getUTCFullYear() - 1);
  day.setUTCDate(day.getUTCDate() + 1);
  return day.toISOString().slice(0, 10);
}

export default function HonestyLine({ run }: { run: RunResult }) {
  const record = useContext(RecordContext);
  const [days, setDays] = useState<DaysAside | null>(null);
  const [asking, setAsking] = useState<"aside" | "open" | "follow" | null>(null);
  const [follow, setFollow] = useState<Follow | null>(null);
  const [freezing, setFreezing] = useState(false);
  const [why, setWhy] = useState("");
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    getDaysAside(run.session_id).then((d) => { if (live) setDays(d); }, () => {});
    getFollow(run.session_id).then((f) => { if (live) setFollow(f); }, () => {});
    return () => { live = false; };
  }, [run.session_id, run.id]);

  const { best_five_share: share = null, costs_paid: costs = null } = run.trade_facts ?? {};
  // Fills rounded to the price step look like a small cost: a script that writes none has none.
  const free = run.rts?.has_costs === false;
  const last = run.rts?.data_used?.last_bar ?? run.equity_series?.dates.at(-1) ?? "";
  const start = days?.start ?? null;
  const viewed = !!start && (run.shows_days_set_aside || String(last).slice(0, 10) >= start);
  const first = last ? yearBefore(String(last)) : "";
  const opened = days?.opened ?? [];
  const simulated = run.rts?.data_used?.simulated;
  const real = simulated?.real;
  const close = () => { setAsking(null); setError(null); };

  return (
    <div className="flex flex-shrink-0 flex-wrap gap-x-4 px-3 pb-1 text-mini text-slate-400" data-testid="honesty-line">
      {simulated && <span data-honest="simulated" className="text-warning" title={simulated.note}>
        simulated history through {simulated.until}
        {real && `; on real prices alone, from ${real.first_day}: ${real.annual_return_pct?.toFixed(2) ?? "n/a"}% a year, max drawdown ${real.max_drawdown_pct?.toFixed(2) ?? "n/a"}%, Sharpe ${real.sharpe?.toFixed(2) ?? "n/a"}`}
      </span>}
      <span data-honest="tries" title={run.rts?.tries?.about ?? undefined}>{run.rts?.tries?.text ?? "tries of this script: not counted in this run"}</span>
      {days && <span data-honest="days">
        days set aside: <span className="text-slate-200">{start ? `from ${start}` : "none"}</span>
        {viewed && <span className="text-slate-200" title="This run shows days that are set aside"> · Already viewed</span>}
        {!start && first && <> · <button type="button" className={LINK} onClick={() => setAsking("aside")}>Set aside the last 12 months</button></>}
        {start && !viewed && record?.openDays && <> · <button type="button" className={LINK} onClick={() => setAsking("open")}>Open them</button></>}
        {days.note && ` ${days.note}`}
      </span>}
      {share !== null && <span data-honest="five" title="Their share of all winning trades' profit, after costs">best five trades: <span className="text-slate-200">{(share * 100).toFixed(0)}% of all winning trades' profit</span></span>}
      {costs !== null && <span data-honest="costs" title="Commission, and fills worse than their price, on the closed trades">costs paid: <span className="text-slate-200">{free ? "none in the script" : money(costs)}</span></span>}
      {(follow || record?.showFollow) && <span data-honest="follow">
        {follow && <>followed since {follow.frozen}: <span className="text-slate-200">{follow.unseen}</span></>}
        {follow && record?.showFollow && <> · <button type="button" className={LINK} title="Test the frozen script on today's prices"
          onClick={() => record.showFollow?.(follow.name)}>Show</button></>}
        {!run.rts?.follow && (!follow || follow.changed) && <>{follow && " · "}<button type="button" className={LINK} onClick={() => setAsking("follow")}>
          {follow ? "Follow this version too" : "Freeze and follow"}</button></>}
      </span>}
      <ConfirmDialog
        open={asking === "follow"}
        title="Freeze and follow this script?"
        message={`The script, its settings and its data stay as this run had them. Every new day is then one that nobody has seen. photontest evening adds the new days, and so does Show.${start && !viewed ? ` The days set aside from ${start} are the first unseen ones, and they are opened now.` : ""}`}
        confirmLabel={freezing ? "Freezing…" : "Freeze and follow"}
        confirmDisabled={freezing}
        onConfirm={() => {
          setFreezing(true);
          startFollow(run.session_id, run.id).then((f) => { setFollow(f); close(); }, (e) => setError(errorText(e))).finally(() => setFreezing(false));
        }}
        onCancel={close}
      >
        {error && <p role="alert" className="mt-2 text-mini text-slate-200">{error}</p>}
      </ConfirmDialog>
      <ConfirmDialog
        open={asking === "aside"}
        title="Set these days aside?"
        message={`Every later Test, Optimize and report of this script stops before ${first}. The date cannot be moved. You can open the days later, with a reason.${String(last) >= first ? " This run has already shown them, so they count as already viewed." : ""}`}
        confirmLabel={`Set aside from ${first}`}
        onConfirm={() => { setDaysAside(run.session_id, first).then((d) => { setDays(d); close(); record?.refresh?.(); }, (e) => setError(errorText(e))); }}
        onCancel={close}
      >
        {error && <p role="alert" className="mt-2 text-mini text-slate-200">{error}</p>}
      </ConfirmDialog>
      <ConfirmDialog
        open={asking === "open"}
        title={opened.length ? "Open these days again?" : "Open these days?"}
        message={`A Test of the script as it stands shows the days from ${start} alone. The opening and your reason are recorded.${opened.length ? ` Opened before: ${opened.join("; ")}.` : ""}`}
        confirmLabel="Open and Test"
        confirmDisabled={!why.trim()}
        onConfirm={() => { record?.openDays?.(why.trim(), opened.length > 0); setWhy(""); close(); }}
        onCancel={close}
      >
        <textarea aria-label="Why open them now?" placeholder="Why open them now?" value={why} onChange={(e) => setWhy(e.target.value)} rows={2}
          className="mt-2 w-full rounded border border-slate-700 bg-slate-900 px-2 py-1 text-tiny text-slate-200" />
      </ConfirmDialog>
    </div>
  );
}
