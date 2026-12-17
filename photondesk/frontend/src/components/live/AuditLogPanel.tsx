// Audit log tab: the daemon's operator audit log for this deployment plus global
// events (kill switch), newest first. PhotonDesk's own actions show actor "photondesk".

import { useEffect, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type { AuditEvent } from "@/types/live";
import { DASH, fmtTime, errorText } from "./liveFormat";

const detail = (event: AuditEvent, key: string): string => {
  const value = event.details?.[key];
  return value === undefined || value === null ? DASH : String(value);
};

const COLUMNS: DataColumn<AuditEvent>[] = [
  { align: "left", key: "time", label: "Time", value: (r) => r.event_id, text: (r) => fmtTime(r.timestamp) },
  { align: "left", key: "actor", label: "Actor", text: (r) => r.actor },
  { align: "left", key: "action", label: "Action", text: (r) => r.action, className: "font-mono" },
  { align: "left", key: "reason", label: "Reason", text: (r) => detail(r, "reason"), className: "whitespace-normal!" },
  { align: "left", key: "entity", label: "Applies to", text: (r) => (r.entity_id === "global" ? "all deployments" : r.entity_id ?? DASH), className: "text-slate-400" },
];

export default function AuditLogPanel({ deploymentId, refreshKey }: { deploymentId: string; refreshKey: number }) {
  const [events, setEvents] = useState<AuditEvent[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listAuditEvents(deploymentId, 200)
      .then((rows) => { setEvents(rows); setError(null); })
      .catch((e: unknown) => setError(errorText(e)));
  }, [deploymentId, refreshKey]);

  if (error) return <div className="text-mini text-red-400">Audit log unavailable: {error}</div>;
  if (!events) return <div className="text-mini text-slate-500">Loading audit log…</div>;
  return (
    <DataTable
      columns={COLUMNS}
      rows={events}
      rowKey={(r) => String(r.event_id)}
      ariaLabel="Operator audit log"
      initialSort={[{ key: "time", desc: true }]}
      emptyText="No operator actions recorded"
    />
  );
}
