// The end of the Problems tab: every row of the daemon's fault table with its level, scope, what
// happens automatically and what clears it. Codes active in the deployment's
// latest event are marked and sorted first.

import { useEffect, useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { FaultRuleRow } from "@/types/live";
import { LevelBadge, faultCode, errorText } from "./liveFormat";

const LEVEL_RANK: Record<string, number> = { halt: 0, critical: 1, degraded: 2, warning: 3, info: 4 };

interface Row extends FaultRuleRow {
  active: string[];
}

const COLUMNS: DataColumn<Row>[] = [
  {
    align: "left", key: "active", label: "Now",
    value: (r) => (r.active.length ? 1 : 0),
    text: (r) => (r.active.length ? `active: ${r.active.join(", ")}` : ""),
    render: (r) => (r.active.length ? <span className="font-semibold text-red-300" title={r.active.join(", ")}>active</span> : null),
  },
  { align: "left", key: "code", label: "Code", text: (r) => r.code, className: "font-mono" },
  { align: "left", key: "level", label: "Level", value: (r) => LEVEL_RANK[r.level] ?? 9, text: (r) => r.level, render: (r) => <LevelBadge level={r.level} /> },
  { align: "left", key: "scope", label: "Scope", text: (r) => r.scope },
  { align: "left", key: "response", label: "What happens automatically", text: (r) => r.response, className: "whitespace-normal! min-w-[220px]" },
  { align: "left", key: "clear_rule", label: "What clears it", text: (r) => r.clear_rule, className: "whitespace-normal! min-w-[220px]" },
];

export default function FaultTablePanel({ deploymentId, activeFaults }: { deploymentId: string; activeFaults: string[] }) {
  const [rows, setRows] = useState<FaultRuleRow[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.getFaultTable(deploymentId)
      .then((data) => { setRows(data); setError(null); })
      .catch((e: unknown) => setError(errorText(e)));
  }, [deploymentId]);

  const tableRows = useMemo<Row[]>(() => {
    const active = new Map<string, string[]>();
    for (const reason of activeFaults) {
      const code = faultCode(reason);
      active.set(code, [...(active.get(code) ?? []), reason]);
    }
    return (rows ?? []).map((row) => ({ ...row, active: active.get(row.code) ?? [] }));
  }, [rows, activeFaults]);

  if (error) return <div className="text-mini text-red-400">Fault table unavailable: {error}</div>;
  if (!rows) return <div className="text-mini text-slate-500">Loading fault table…</div>;

  return (
    <div className="space-y-2">
      <details>
      <summary className="cursor-pointer text-mini font-semibold text-slate-400">Every problem PhotonLive can report</summary>
      <p className="text-mini text-slate-400">
        {rows.length} fault codes from the daemon. Info and Warning keep trading; Degraded makes one event
        reduce-only; Halt stops the deployment until its clear rule is met.
      </p>
      <DataTable
        columns={COLUMNS}
        rows={tableRows}
        rowKey={(r) => r.code}
        ariaLabel="Fault table"
        initialSort={[{ key: "active", desc: true }, { key: "level", desc: false }]}
        rowClassName={(r) => (r.active.length ? "bg-red-500/10" : "")}
      />
      </details>
    </div>
  );
}
