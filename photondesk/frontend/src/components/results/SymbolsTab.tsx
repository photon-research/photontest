// G4 Symbols: the account's closed trades of the period by symbol, as bars and
// as a sortable table. A click on either opens the Trades tab on that symbol.

import { useMemo } from "react";
import { moneyCents } from "@/utils/metricFormat";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { computeStrategyStats, type StrategyStatsRow } from "@/utils/strategyStats";
import { STRATEGY_STATS_COLUMNS } from "@/constants/statsColumns";
import type { ResultWindow } from "@/utils/resultPeriod";
import { accountTrades } from "@/utils/tradeCharts";
import { SymbolRowBars } from "./SymbolBars";
import { tradeFunding } from "@/utils/tradeFields";
import type { TradeRecord } from "@/types/run";

interface SymbolRow extends StrategyStatsRow {
  funding: number | null;
}

const TOTAL = "All symbols";

const funding = tradeFunding;

function withFunding(rows: StrategyStatsRow[], trades: TradeRecord[], key: (t: TradeRecord) => string): SymbolRow[] {
  const sums = new Map<string, number>();
  for (const t of trades) {
    const f = funding(t);
    if (f !== null) sums.set(key(t), (sums.get(key(t)) ?? 0) + f);
  }
  return rows.map((r) => ({ ...r, funding: sums.has(r.name) ? sums.get(r.name)! : null }));
}

interface Props {
  trades: TradeRecord[] | null;
  window?: ResultWindow | null;
  onSelectSymbol?: (symbol: string) => void;
  currency?: string | null;
}

export default function SymbolsTab({ trades, window: win, onSelectSymbol, currency }: Props) {
  const inPeriod = useMemo(() => accountTrades(trades, win ?? null), [trades, win]);
  const hasFunding = inPeriod.some((t) => funding(t) !== null);
  const rows = useMemo(
    () => withFunding(computeStrategyStats(inPeriod, "symbol"), inPeriod, (t) => t.symbol || "—"),
    [inPeriod],
  );
  const total = useMemo(() => {
    const all = inPeriod.map((t) => ({ ...t, symbol: TOTAL }));
    return withFunding(computeStrategyStats(all, "symbol"), all, () => TOTAL);
  }, [inPeriod]);

  const columns: DataColumn<SymbolRow>[] = useMemo(() => [
    { key: "name", label: "Symbol", align: "left", text: (r) => r.name, className: "font-medium" },
    ...STRATEGY_STATS_COLUMNS.map((col): DataColumn<SymbolRow> => {
      const pick = (r: SymbolRow): number | null => {
        const v = r[col.key as keyof StrategyStatsRow];
        return typeof v === "number" && !Number.isNaN(v) ? v : null;
      };
      return {
        key: col.key,
        label: col.label,
        value: pick,
        text: (r) => {
          const v = pick(r);
          return v === null ? "—" : v === Infinity ? "∞" : v === -Infinity ? "-∞" : col.format(v).replace("$", currency ? `${currency} ` : "$$");
        },
        polarity: col.higherIsBetter ? "higher" : "lower",
      };
    }),
    ...(hasFunding
      ? [{
          key: "funding",
          label: "Funding",
          title: "Funding the symbol's trades paid (negative) or received over their life",
          value: (r: SymbolRow) => r.funding,
          text: (r: SymbolRow) => (r.funding === null ? "—" : moneyCents(r.funding)),
          polarity: "higher" as const,
        }]
      : []),
  ], [hasFunding, currency]);

  if (inPeriod.length === 0) {
    return <div className="h-full flex items-center justify-center text-tiny text-slate-500">No trades closed in this period</div>;
  }

  return (
    <div className="h-full overflow-auto" data-testid="symbols-tab">
      <SymbolRowBars rows={rows} onSelectSymbol={onSelectSymbol} currency={currency} />
      <div className="p-3 border-t border-slate-800">
        <div className="text-mini text-slate-500 mb-2">
          Trades that closed in the period, by symbol. Click a symbol to see its trades.
        </div>
        <DataTable
          columns={columns}
          rows={rows}
          footerRows={total}
          rowKey={(r) => r.name}
          ariaLabel="Statistics by symbol"
          initialSort={[{ key: "totalPnl", desc: true }]}
          onRowClick={onSelectSymbol ? (r) => { if (r.name !== TOTAL) onSelectSymbol(r.name); } : undefined}
          rowClassName={() => (onSelectSymbol ? "cursor-pointer" : "")}
        />
      </div>
    </div>
  );
}
