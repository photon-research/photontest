// Positions, trades and P&L by strategy (sleeve), computed from the daemon's fill
// allocations and marks.
import { useEffect, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { SleevePnl, SleeveRow, SleeveSymbol } from "@/types/live";
import { DASH, PnlCell, errorText, fmtNum, fmtPnl, fmtTime } from "./liveFormat";

const pnlColumn = <R,>(key: string, label: string, get: (r: R) => number | null, pct?: (r: R) => number | null,
  reason?: (r: R) => string | null): DataColumn<R> => ({
  key, label, value: get, text: (r) => fmtPnl(get(r)),
  render: (r) => <PnlCell value={get(r)} pct={pct ? pct(r) : undefined} reason={reason ? reason(r) : null} />,
});

const SLEEVE_COLUMNS: DataColumn<SleeveRow>[] = [
  { key: "sleeve", label: "Strategy", align: "left", text: (r) => r.sleeve },
  { key: "positions", label: "Positions", value: (r) => r.positions, text: (r) => String(r.positions) },
  { key: "gross", label: "Gross value", value: (r) => r.gross_value, text: (r) => fmtPnl(r.gross_value).replace("+", "") },
  pnlColumn("today", "Today", (r) => r.today, (r) => r.today_pct, (r) => r.today_reasons.join("; ") || null),
  pnlColumn("since", "Since start", (r) => r.since_start, (r) => r.since_start_pct),
  pnlColumn("realized", "Realized", (r) => r.realized),
  pnlColumn("unrealized", "Unrealized", (r) => r.unrealized),
  { key: "fees", label: "Fees", value: (r) => r.fees, text: (r) => fmtNum(r.fees, 2) },
  { key: "trades", label: "Trades (today)", value: (r) => r.trades, text: (r) => `${r.trades} (${r.trades_today})` },
];

const SYMBOL_COLUMNS: DataColumn<SleeveSymbol>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol },
  { key: "qty", label: "Qty (fills)", value: (r) => r.quantity, text: (r) => fmtNum(r.quantity, 4) },
  { key: "model", label: "Qty (model)", value: (r) => r.model_quantity, text: (r) => fmtNum(r.model_quantity, 4),
    render: (r) => <span className={r.model_quantity !== null && Math.abs(r.model_quantity - r.quantity) > 1e-9 ? "text-amber-300" : ""}>{fmtNum(r.model_quantity, 4)}</span> },
  { key: "avg", label: "Avg cost", value: (r) => r.avg_cost, text: (r) => fmtNum(r.avg_cost, 4) },
  { key: "mark", label: "Mark", value: (r) => r.mark, text: (r) => fmtNum(r.mark, 4) },
  pnlColumn("today", "Today", (r) => r.today, undefined, (r) => r.today_basis),
  { key: "today_basis", label: "Today basis", align: "left", text: (r) => r.today_basis ?? DASH },
  pnlColumn("since", "Since start", (r) => r.since_start),
  pnlColumn("realized", "Realized", (r) => r.realized),
  pnlColumn("unrealized", "Unrealized", (r) => r.unrealized),
  { key: "fills", label: "Fills (today)", value: (r) => r.fills, text: (r) => `${r.fills} (${r.fills_today})` },
];

export default function SleevePnlPanel({ deploymentId, pollIntervalMs = 30_000 }: { deploymentId: string; pollIntervalMs?: number }) {
  const [data, setData] = useState<SleevePnl | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  useEffect(() => {
    let active = true;
    const load = () => api.getSleevePnl(deploymentId)
      .then((value) => { if (active) { setData(value); setError(null); } })
      .catch((e: unknown) => { if (active) setError(errorText(e)); });
    void load();
    const timer = setInterval(load, pollIntervalMs);
    return () => { active = false; clearInterval(timer); };
  }, [deploymentId, pollIntervalMs]);

  if (error && !data) return <div className="text-mini text-red-400">Results by strategy unavailable: {error}</div>;
  if (!data) return <div className="text-mini text-slate-500">Loading strategies...</div>;
  const sleeve = data.sleeves.find((row) => row.sleeve === selected) ?? null;
  const check = data.check;
  return (
    <section className="space-y-3" aria-label="By strategy since the start">
      <div className="text-mini text-amber-300">Computed by PhotonDesk: {data.basis}.</div>
      <div className="text-micro text-slate-500">
        Marks observed {fmtTime(data.marks_observed_at)} · model positions {fmtTime(data.model_observed_at)} · today from {fmtTime(data.day_start)} · {data.fill_count} fills
        {data.skipped_fills > 0 ? ` (${data.skipped_fills} without price or time skipped)` : ""}
        {data.capital !== null ? ` · % of book capital ${fmtPnl(data.capital).replace("+", "")}` : " · % unavailable: book capital unknown"}
        {data.other_fee_currencies.length > 0 ? ` · fees in ${data.other_fee_currencies.join(", ")} left out` : ""}
      </div>
      {error && <div className="text-mini text-red-300">Last refresh failed: {error}</div>}
      {data.sleeves.length === 0 ? (
        <div className="text-mini text-slate-500">No allocated fills or model positions yet. Fills are collected at each scheduled cycle.</div>
      ) : (
        <DataTable columns={SLEEVE_COLUMNS} rows={data.sleeves} rowKey={(r) => r.sleeve} ariaLabel="By strategy since the start"
          onRowClick={(r) => setSelected(r.sleeve === selected ? null : r.sleeve)} />
      )}
      <div data-testid="sleeve-check" className="text-mini text-slate-400">
        Sum of strategies since start <span className="font-mono">{fmtPnl(check.sleeves_since_start)}</span> · book (PhotonOMS){" "}
        <span className="font-mono">{check.book_since_start === null ? "unavailable" : fmtPnl(check.book_since_start)}</span> · residual{" "}
        <span className="font-mono">{fmtPnl(check.residual)}</span>
        <span className="ml-1 text-micro text-slate-500">({check.basis})</span>
      </div>
      {sleeve && (
        <div className="space-y-1">
          <h4 className="text-mini font-semibold text-slate-400">{sleeve.sleeve}: symbols</h4>
          <DataTable columns={SYMBOL_COLUMNS} rows={sleeve.symbols} rowKey={(r) => r.symbol} ariaLabel={`${sleeve.sleeve} symbols`} />
        </div>
      )}
      {!sleeve && data.sleeves.length > 0 && <div className="text-micro text-slate-500">Click a strategy for its symbols.</div>}
    </section>
  );
}
