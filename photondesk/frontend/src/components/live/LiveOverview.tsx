// Every deployment of every named daemon in one table: state, level, cycles and
// day P&L (PhotonOMS books only; other brokers show why it is unavailable).
// Disabled deployments are hidden unless asked for.
import { useLiveStore } from "@/stores/liveStore";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { OverviewDeployment } from "@/types/live";
import { DASH, LevelBadge, PnlCell, fmtTime } from "./liveFormat";

type Row = OverviewDeployment & { daemon: string };

const COLUMNS: DataColumn<Row>[] = [
  { key: "daemon", label: "Daemon", align: "left", text: (r) => r.daemon },
  { key: "name", label: "Deployment", align: "left", text: (r) => r.name },
  { key: "mode", label: "Mode", align: "left", text: (r) => r.mode,
    render: (r) => r.mode === "live" ? <span className="font-semibold text-red-300">live</span> : r.mode },
  { key: "state", label: "State", align: "left", text: (r) => r.state },
  { key: "level", label: "Level", align: "left", text: (r) => r.level ?? DASH,
    render: (r) => r.level ? <LevelBadge level={r.level} /> : DASH },
  { key: "last", label: "Last cycle", align: "left", text: (r) => fmtTime(r.last_run_at) },
  { key: "next", label: "Next cycle", align: "left", text: (r) => fmtTime(r.next_cycle_due_at) },
  { key: "day", label: "Day P&L", value: (r) => r.pnl.day?.value ?? null,
    text: (r) => String(r.pnl.day?.value ?? "unavailable"),
    render: (r) => <PnlCell value={r.pnl.day?.value} pct={r.pnl.day?.pct ?? null} currency={r.pnl.currency} reason={r.pnl.reason} /> },
  { key: "since", label: "Since start", value: (r) => r.pnl.since_start?.value ?? null,
    text: (r) => String(r.pnl.since_start?.value ?? "unavailable"),
    render: (r) => <PnlCell value={r.pnl.since_start?.value} pct={r.pnl.since_start?.pct ?? null} currency={r.pnl.currency} reason={r.pnl.reason} /> },
];

export default function LiveOverview() {
  const overview = useLiveStore((s) => s.overview);
  const overviewError = useLiveStore((s) => s.overviewError);
  const showDisabled = useLiveStore((s) => s.showDisabled);
  const setShowDisabled = useLiveStore((s) => s.setShowDisabled);
  const openDeployment = useLiveStore((s) => s.openDeployment);

  if (!overview) {
    return <div className="p-4 text-mini text-slate-500">{overviewError ? `Overview unavailable: ${overviewError}` : "Loading overview..."}</div>;
  }
  const all: Row[] = overview.daemons.flatMap((daemon) => daemon.deployments.map((row) => ({ ...row, daemon: daemon.name })));
  const rows = showDisabled ? all : all.filter((row) => row.state !== "disabled");
  const hidden = all.length - rows.length;
  const down = overview.daemons.filter((daemon) => !daemon.available);
  return (
    <div className="h-full overflow-y-auto p-3 space-y-2" aria-label="Live overview">
      {down.map((daemon) => (
        <div key={daemon.name} role="alert" className="rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-mini text-red-200">
          Daemon {daemon.name} ({daemon.url}) not reachable: {daemon.error}
        </div>
      ))}
      {overview.daemons.filter((daemon) => daemon.kill_switch_active).map((daemon) => (
        <div key={`${daemon.name}-kill`} className="rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-mini text-red-200">
          Kill switch is active on daemon {daemon.name}.
        </div>
      ))}
      <div className="flex items-center gap-3 text-mini text-slate-400">
        <span>{rows.length} deployments on {overview.daemons.length} daemons</span>
        <label className="flex items-center gap-1 cursor-pointer">
          <input type="checkbox" checked={showDisabled} onChange={(e) => setShowDisabled(e.target.checked)} />
          Show disabled{hidden > 0 ? ` (${hidden} hidden)` : ""}
        </label>
        {overviewError && <span className="text-red-300">Last refresh failed: {overviewError}</span>}
      </div>
      <DataTable
        columns={COLUMNS}
        rows={rows}
        rowKey={(r) => `${r.daemon}:${r.deployment_id}`}
        ariaLabel="Deployments across daemons"
        onRowClick={(r) => openDeployment(r.daemon, r.deployment_id)}
        emptyText="No deployments"
      />
      <div className="text-micro text-slate-500">
        Day P&L: PhotonOMS book (day = change of equity minus allocated capital since the previous close, % of start-of-day equity; since start % of allocated capital). Other brokers: unavailable, hover for the reason. Click a row to open it.
      </div>
    </div>
  );
}
