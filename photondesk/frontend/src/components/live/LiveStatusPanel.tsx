// Status tab: cycle and fault level, the deployment identity pin, the 25% peak
// loss limit and protection per symbol. Everything comes from the daemon's
// stored records (GET /deployments/{id}/live-state); the broker is not asked.

import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { LiveState, SymbolProtection } from "@/types/live";
import { DASH, LEVEL_CLASS, LevelBadge, fmtMoney, fmtNum, fmtPct, fmtTime } from "./liveFormat";

const AUTHORITY_TEXT: Record<string, string> = {
  full: "Plain protective orders allowed (deployment active).",
  reduce_only: "Reduce-only protection only (halted).",
  keep: "Keep required reduce-only stops; nothing plain (disabled, operator halt or kill switch).",
  none: "No automatic broker change at all, protection included.",
};

export const STATUS_TEXT: Record<string, { text: string; cls: string }> = {
  working: { text: "Stop working", cls: "text-green-400" },
  pending: { text: "Re-derive after fill", cls: "text-amber-300" },
  missing: { text: "Stop missing", cls: "text-red-400 font-semibold" },
  containing: { text: "Being closed", cls: "text-orange-400" },
  contained: { text: "Closed (contained)", cls: "text-slate-400" },
  not_required: { text: "No stop required", cls: "text-slate-500" },
};

export function Card({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="rounded border border-slate-800 bg-slate-900/60 p-3">
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-2">{title}</h3>
      {children}
    </section>
  );
}

export function Row({ label, value, mono }: { label: string; value: React.ReactNode; mono?: boolean }) {
  return (
    <div className="flex gap-2 text-mini py-0.5">
      <span className="w-36 flex-shrink-0 text-slate-500">{label}</span>
      <span className={`min-w-0 break-all text-slate-200 ${mono ? "font-mono" : ""}`}>{value}</span>
    </div>
  );
}

function LossLimit({ state }: { state: LiveState }) {
  const l = state.loss_limit;
  const drawdown = l.drawdown_fraction ?? 0;
  const used = l.limit_fraction > 0 ? Math.min(Math.max(drawdown / l.limit_fraction, 0), 1) : 0;
  const barClass = l.halted || used >= 1 ? "bg-red-500" : used >= 0.6 ? "bg-amber-400" : "bg-green-500";
  return (
    <Card title={`Peak-loss limit (${fmtPct(l.limit_fraction)} below peak)`}>
      {l.peak_equity === null ? (
        <div className="text-mini text-slate-500">No peak recorded yet (no engine event has observed the account).</div>
      ) : (
        <>
          <div className="mb-2" aria-label="Share of the loss limit used">
            <div className="h-2 w-full rounded bg-slate-800 overflow-hidden">
              <div className={`h-full ${barClass}`} style={{ width: `${(used * 100).toFixed(1)}%` }} />
            </div>
            <div className="mt-0.5 text-micro text-slate-500">
              {fmtPct(drawdown)} below peak · limit {fmtPct(l.limit_fraction)}
            </div>
          </div>
          <Row label="Peak equity" value={fmtMoney(l.peak_equity)} />
          <Row label="Last equity" value={`${fmtMoney(l.last_equity)} at ${fmtTime(l.last_equity_at)}`} />
          <Row label="Halts at" value={fmtMoney(l.threshold_equity)} />
          <Row
            label="Distance to limit"
            value={
              <span className={l.distance_to_limit_fraction !== null && l.distance_to_limit_fraction <= 0 ? "text-red-400" : ""}>
                {fmtPct(l.distance_to_limit_fraction)} of peak
              </span>
            }
          />
          {l.acknowledged_equity !== null && (
            <Row label="Acknowledged at" value={`${fmtMoney(l.acknowledged_equity)} (operator enable; a further fall halts again)`} />
          )}
          {l.halted && (
            <div className="mt-1 text-mini text-red-300">
              Halted by the loss limit: no entries; required stops and model exits continue. Review, then Enable or flatten.
            </div>
          )}
        </>
      )}
    </Card>
  );
}

/** The working stop's price, else the price the model decided for it. */
const stopPrice = (r: SymbolProtection): number | null =>
  r.children.find((c) => c.kind === "stop")?.price ?? r.owners.find((o) => o.stop_price !== null)?.stop_price ?? null;

export const PROTECTION_COLUMNS: DataColumn<SymbolProtection>[] = [
  { align: "left", key: "symbol", label: "Symbol", text: (r) => r.symbol, className: "font-medium" },
  {
    align: "left", key: "status", label: "Required stop",
    text: (r) => STATUS_TEXT[r.status]?.text ?? r.status,
    render: (r) => <span className={STATUS_TEXT[r.status]?.cls ?? ""}>{STATUS_TEXT[r.status]?.text ?? r.status}</span>,
  },
  {
    align: "left", key: "mode", label: "Order type",
    text: (r) => (r.order_mode === "plain" ? "Plain" : r.order_mode === "reduce_only" ? "Reduce-only" : DASH),
  },
  { key: "stop", label: "Stop price", align: "right", value: stopPrice, text: (r) => fmtNum(stopPrice(r), 6) },
  { key: "owner", label: "Model qty", align: "right", value: (r) => r.owner_quantity, text: (r) => fmtNum(r.owner_quantity, 6) },
  { key: "broker", label: "Broker qty", align: "right", value: (r) => r.broker_quantity, text: (r) => fmtNum(r.broker_quantity, 6) },
  { align: "left", key: "owners", label: "Owners", text: (r) => r.owners.map((o) => o.strategy_id).join(", ") || DASH, className: "text-slate-400" },
];

export default function LiveStatusPanel({ state }: { state: LiveState }) {
  const halted = state.state === "halted";
  const symbols = state.protection.symbols;
  const missing = symbols.filter((s) => s.status === "missing").length;
  return (
    <div className="space-y-3">
      <div className="grid gap-3 md:grid-cols-2">
        <Card title="Cycle and faults">
          <Row label="State" value={<span className={halted ? "text-red-400 font-semibold" : state.state === "active" ? "text-green-400" : "text-slate-400"}>{state.state.toUpperCase()}{state.reason ? ` · ${state.reason}` : ""}</span>} />
          <Row label="Fault level" value={<LevelBadge level={state.level} />} />
          <Row label="Last cycle" value={fmtTime(state.last_cycle_completed_at)} />
          <Row label="Next cycle due" value={fmtTime(state.next_cycle_due_at)} />
          <Row label="Kill switch" value={state.kill_switch_active ? <span className="text-red-400 font-semibold">ON</span> : "off"} />
          <div className="mt-2 text-mini text-slate-500">Active faults (latest event)</div>
          {state.faults.length === 0 ? (
            <div className="text-mini text-slate-400">None</div>
          ) : (
            <ul className="mt-0.5 space-y-0.5">
              {state.faults.map((reason) => (
                <li key={reason} className="text-mini font-mono text-slate-200">{reason}</li>
              ))}
            </ul>
          )}
        </Card>
        <Card title="Deployment identity pin">
          {state.identity ? (
            <>
              <Row label="Engine release" value={state.identity.engine_release} mono />
              <Row label="Portfolio version" value={state.identity.portfolio_version} mono />
              <Row label="Options digest" value={state.identity.options_digest} mono />
              {state.identity_count > 1 && (
                <div className="mt-1 text-mini text-amber-300">
                  {state.identity_count} versions recorded for this deployment; the latest is shown.
                </div>
              )}
            </>
          ) : (
            <div className="text-mini text-slate-500">Not pinned yet: the engine path records it at activation.</div>
          )}
        </Card>
      </div>
      <LossLimit state={state} />
      <Card title="Protection per symbol">
        <div className="mb-2 text-mini text-slate-400">
          <span className={LEVEL_CLASS[state.protection.authority === "full" ? "ok" : state.protection.authority === "none" ? "halt" : "warning"]}>
            {AUTHORITY_TEXT[state.protection.authority] ?? state.protection.authority}
          </span>
          {state.protection.event_id && <span className="text-slate-500"> · as recorded at event {state.protection.event_id}</span>}
          {missing > 0 && <span className="ml-2 text-red-400 font-semibold">{missing} required stop{missing > 1 ? "s" : ""} missing</span>}
        </div>
        <DataTable
          columns={PROTECTION_COLUMNS}
          rows={symbols}
          rowKey={(r) => r.symbol}
          ariaLabel="Protection per symbol"
          emptyText="No engine-path positions recorded"
        />
      </Card>
    </div>
  );
}
