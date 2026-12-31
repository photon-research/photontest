// frontend/src/components/live/PositionTable.tsx
import { useEffect, useState } from "react";
import * as api from "@/api/live";
import type { LedgerEntry } from "@/types/live";
import { price } from "@/utils/metricFormat";
import { errorText } from "./liveFormat";

interface Props {
  deploymentId: string;
  pollIntervalMs?: number;
  empty?: string;
}

export default function PositionTable({ deploymentId, pollIntervalMs = 30_000, empty = "No recent trades" }: Props) {
  const [entries, setEntries] = useState<LedgerEntry[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const loadLedger = () => api.getDeploymentLedger(deploymentId, 20)
      .then((data) => {
        if (!active) return;
        setEntries(data);
        setError(null);
      })
      .catch((err: unknown) => {
        if (active) setError(errorText(err));
      });
    void loadLedger();
    const timer = window.setInterval(loadLedger, pollIntervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [deploymentId, pollIntervalMs]);

  if (error) {
    return <div className="text-mini text-red-400 py-2">Error loading trades: {error}</div>;
  }

  if (entries.length === 0) {
    return <div className="text-mini text-slate-500 py-2">{empty}</div>;
  }

  return (
    <table className="w-full text-mini">
      <thead>
        <tr className="text-slate-500 border-b border-slate-800">
          <th className="text-left py-1 px-1">Symbol</th>
          <th className="text-left py-1 px-1">Side</th>
          <th className="text-right py-1 px-1">Qty</th>
          <th className="text-right py-1 px-1">Price</th>
          <th className="text-left py-1 px-1">Strategy</th>
          <th className="text-left py-1 px-1">Filled</th>
        </tr>
      </thead>
      <tbody>
        {entries.map((e) => (
          <tr key={e.entry_id} className="border-b border-slate-800/50 text-slate-300">
            <td className="py-1 px-1 font-medium">{e.symbol}</td>
            <td className="py-1 px-1">{e.side}</td>
            <td className="py-1 px-1 text-right">{e.quantity}</td>
            <td className="py-1 px-1 text-right">{price(e.price)}</td>
            <td className="py-1 px-1 text-slate-500">{e.strategy_name ?? "—"}</td>
            <td className="py-1 px-1 text-slate-500">{e.filled_at.split("T")[0]}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}
