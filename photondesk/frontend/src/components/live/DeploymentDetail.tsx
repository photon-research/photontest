// frontend/src/components/live/DeploymentDetail.tsx
import { useEffect, useState, useRef } from "react";
import * as api from "@/api/live";
import { useLiveStore } from "@/stores/liveStore";
import type {
  DeploymentDetail as DeploymentDetailType,
  LiveRunSummary,
  OperatorWorkspace,
  LiveState,
} from "@/types/live";
import AlertsPanel from "./AlertsPanel";
import PositionTable from "./PositionTable";
import EquityChart from "./EquityChart";
import DeploymentFormDialog from "./DeploymentFormDialog";
import ConfirmDialog from "../common/ConfirmDialog";
import TabBar, { tabPanelId } from "../common/TabBar";
import OperatorActionDialog, { type OperatorAction } from "./OperatorActionDialog";
import LiveStatusPanel from "./LiveStatusPanel";
import FaultTablePanel from "./FaultTablePanel";
import ReconciliationPanel from "./ReconciliationPanel";
import TodayPanel from "./TodayPanel";
import AuditLogPanel from "./AuditLogPanel";
import AccountStatePanel from "./AccountStatePanel";
import HeldOrdersPanel from "./HeldOrdersPanel";
import { LevelBadge, errorText, fmtTime, isBusy } from "./liveFormat";
import { AlertTriangle } from "lucide-react";

const TABS = ["Today", "Status", "Faults", "Reconciliation", "Account", "Audit log"] as const;
type Tab = (typeof TABS)[number];

interface Props {
  deploymentId: string;
  pollIntervalMs?: number;
}

const STATE_COLORS: Record<string, string> = {
  active: "text-green-400",
  disabled: "text-slate-500",
  halted: "text-red-400",
};

const DEFAULT_POLL_MS = 30_000;

export default function DeploymentDetail({ deploymentId, pollIntervalMs = DEFAULT_POLL_MS }: Props) {
  const [detail, setDetail] = useState<DeploymentDetailType | null>(null);
  const [runs, setRuns] = useState<LiveRunSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [showEdit, setShowEdit] = useState(false);
  const [showDelete, setShowDelete] = useState(false);
  const [action, setAction] = useState<OperatorAction | null>(null);
  const [operator, setOperator] = useState<OperatorWorkspace | null>(null);
  const [operatorError, setOperatorError] = useState<string | null>(null);
  const [liveState, setLiveState] = useState<LiveState | null>(null);
  const [liveStateError, setLiveStateError] = useState<string | null>(null);
  const requestedTab = useLiveStore((s) => s.requestedTab);
  const clearRequestedTab = useLiveStore((s) => s.clearRequestedTab);
  const linkedTab = (TABS as readonly string[]).includes(requestedTab ?? "") ? (requestedTab as Tab) : null;
  const [tab, setTabState] = useState<Tab>(() => linkedTab ?? "Today");
  const [auditKey, setAuditKey] = useState(0);

  const enableDeployment = useLiveStore((s) => s.enableDeployment);
  const disableDeployment = useLiveStore((s) => s.disableDeployment);
  const haltDeployment = useLiveStore((s) => s.haltDeployment);
  const storeDeleteDeployment = useLiveStore((s) => s.deleteDeployment);
  const accountStateDate = useLiveStore((s) => s.accountStateDate);
  const setAccountStateDate = useLiveStore((s) => s.setAccountStateDate);

  // A digest link asks for a view (normally Account); the user's own choice wins.
  useEffect(() => {
    if (linkedTab) setTabState(linkedTab);
  }, [linkedTab]);
  const setTab = (next: Tab) => {
    if (requestedTab !== null) clearRequestedTab();
    setTabState(next);
  };

  const fetchAll = useRef<() => void>(() => {});

  useEffect(() => {
    fetchAll.current = () => {
      api.getDeploymentSnapshot(deploymentId)
        .then((snap) => {
          setDetail(snap.deployment);
          setError(null);
          setBusy(null);
        })
        .catch((err: unknown) => {
          if (isBusy(err)) setBusy(errorText(err));
          else setError(errorText(err));
        });

      api.listDeploymentRuns(deploymentId, 10).then(setRuns).catch(() => {});
      api.getOperatorWorkspace(deploymentId)
        .then((workspace) => {
          setOperator(workspace);
          setOperatorError(null);
        })
        .catch((reason: unknown) => {
          if (!isBusy(reason)) setOperatorError(errorText(reason));
        });
      api.getLiveState(deploymentId)
        .then((state) => {
          setLiveState(state);
          setLiveStateError(null);
        })
        .catch((reason: unknown) => {
          setLiveStateError(errorText(reason));
        });
    };

    fetchAll.current();

    const timerId = setInterval(() => fetchAll.current(), pollIntervalMs);
    return () => clearInterval(timerId);
  }, [deploymentId, pollIntervalMs]);

  if (error && !detail) {
    return (
      <div className="p-4 space-y-2">
        <div className="text-tiny text-red-400">Failed to load deployment: {error}</div>
        <button
          type="button"
          onClick={() => fetchAll.current()}
          className="text-mini text-slate-400 hover:text-slate-200 cursor-pointer"
        >
          Retry
        </button>
      </div>
    );
  }

  if (!detail) {
    return <div className="text-tiny text-slate-500 p-4">{busy ?? "Loading..."}</div>;
  }

  const isLive = detail.mode === "live";
  const isScript = /\.rts$/i.test(detail.portfolio_ref);

  return (
    <div className="h-full overflow-y-auto p-3 space-y-4">
      {busy && !error && <div role="status" className="text-mini text-slate-300">{busy} You see the last data.</div>}
      {error && (
        <div role="status" className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-mini text-amber-200">
          Live view refresh failed; showing the last good data: {error}
        </div>
      )}
      {actionError && (
        <div role="alert" className="rounded border border-red-500/30 bg-red-500/10 p-2 text-mini text-red-200">
          {actionError}
        </div>
      )}
      {/* Header */}
      <div>
        <div className="flex items-center gap-2">
          <h2 className="text-snug font-semibold text-slate-200">{detail.name}</h2>
          <span className={`text-mini font-medium ${STATE_COLORS[detail.state] ?? "text-slate-500"}`}>
            {detail.state.toUpperCase()}
          </span>
          {liveState?.level && <LevelBadge level={liveState.level} />}
          <span className="text-mini px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
            {detail.mode}
          </span>
          {isLive ? (
            <span className="rounded bg-red-600 px-1.5 py-0.5 text-mini font-semibold text-white">
              LIVE — REAL MONEY
            </span>
          ) : null}
          <div className="flex-1" />
          {/* Operator actions: each one asks for confirmation and a reason (audit log) */}
          {detail.state === "active" && (
            <button onClick={() => setAction("halt")} className="text-mini font-semibold text-red-400 hover:text-red-300 cursor-pointer">Halt</button>
          )}
          {(detail.state === "disabled" || detail.state === "halted") && (
            <button onClick={() => setAction("enable")} className="text-mini text-green-400 hover:text-green-300 cursor-pointer">Enable</button>
          )}
          {(detail.state === "active" || detail.state === "halted") && (
            <button onClick={() => setAction("disable")} className="text-mini text-amber-400 hover:text-amber-300 cursor-pointer">Disable</button>
          )}
          <button onClick={() => setShowEdit(true)} className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer">Edit</button>
          <button onClick={() => setShowDelete(true)} className="text-mini text-red-400 hover:text-red-300 cursor-pointer">Delete</button>
        </div>
        <div className="text-mini text-slate-500 mt-0.5">
          {detail.portfolio_ref} · {detail.broker_ref} · {detail.account_ref}
        </div>
        {isScript && detail.state === "disabled" && (
          <div className="mt-1 text-mini text-slate-200">Nothing trades until you start it with Enable.</div>
        )}
        <div className="mt-2 flex items-start gap-2 rounded border border-amber-500/25 bg-amber-500/10 px-2 py-1.5 text-mini text-amber-100">
          <AlertTriangle size={13} className="mt-0.5 flex-shrink-0 text-amber-300" aria-hidden="true" />
          <div>
            <span className="font-semibold">Dedicated account</span>
            <span className="text-amber-200/80"> · This deployment is the sole writer for the entire broker account. Halt, enable and disable act through the live daemon and go into its audit log.</span>
          </div>
        </div>
      </div>

      {/* Confirm before send: a held list waits here for the operator's yes (only when one exists) */}
      <HeldOrdersPanel deploymentId={deploymentId} pollIntervalMs={pollIntervalMs} live={isLive}
        onChanged={() => { setAuditKey((k) => k + 1); fetchAll.current(); }} />

      <TabBar tabs={TABS} value={tab} onChange={setTab} ariaLabel="Deployment views" idPrefix="live-deployment" className="border-b border-slate-800" />
      <div id={tabPanelId("live-deployment")} role="tabpanel" className="space-y-4">
        {tab === "Today" && <TodayPanel deploymentId={deploymentId} active={detail.state === "active"} liveState={liveState}
          linkedDay={linkedTab === "Today" ? accountStateDate : null} />}
        {(tab === "Status" || tab === "Faults") && liveStateError && (
          <div className="rounded border border-red-500/30 bg-red-500/10 p-2 text-mini text-red-200">
            Live state unavailable: {liveStateError}
          </div>
        )}
        {tab === "Status" && (liveState ? <LiveStatusPanel state={liveState} /> : !liveStateError && <div className="text-mini text-slate-500">Loading live state...</div>)}
        {tab === "Faults" && <FaultTablePanel activeFaults={liveState?.faults ?? []} />}
        {tab === "Reconciliation" && <ReconciliationPanel deploymentId={deploymentId} />}
        {tab === "Audit log" && <AuditLogPanel deploymentId={deploymentId} refreshKey={auditKey} />}
        {tab === "Account" && (
          <>
        {/* The shared account-state snapshot (same object as the daily digest) */}
        <AccountStatePanel
          deploymentId={deploymentId}
          date={accountStateDate}
          onDateChange={setAccountStateDate}
          pollIntervalMs={pollIntervalMs}
        />

        {/* Equity Chart */}
        <section>
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">Equity</h3>
          <EquityChart deploymentId={deploymentId} />
        </section>

        {/* Broker-truth operator view: a separate fresh read, not part of the snapshot */}
        <section>
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">Operator Evidence</h3>
          {operatorError ? (
            <div className="rounded border border-red-500/30 bg-red-500/10 p-2 text-mini text-red-200">
              Operator evidence unavailable: {operatorError}
            </div>
          ) : operator ? (
            <div className="rounded border border-slate-800 bg-slate-900/70 p-3 space-y-2 text-mini text-slate-300">
              <div className="text-micro text-slate-500">
                Fresh broker read through the daemon at {fmtTime(typeof operator.account.account.timestamp === "string" ? operator.account.account.timestamp : null)}; not part of the account-state snapshot above.
              </div>
              <div className="flex flex-wrap gap-3">
                <span>Execution: {operator.execution_state.state}</span>
                <span>Account: {String(operator.account.account.account_id ?? "unavailable")}</span>
                <span>Open incidents: {operator.incidents.length}</span>
                <span>Latest batch: {operator.latest_run?.status ?? "none"}</span>
              </div>
              <div className="text-slate-500 break-all">
                Expected account: {operator.account.expected_account_ref} · Broker positions: {operator.account.positions.length} · Open orders: {operator.account.orders.length}
              </div>
            </div>
          ) : (
            <div className="text-mini text-slate-500">Loading operator evidence...</div>
          )}
        </section>

        {/* Recent Trades */}
        <section>
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">Recent Trades</h3>
          <PositionTable deploymentId={deploymentId} />
        </section>

        {/* Run History */}
        <section>
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">Runs</h3>
          {runs.length === 0 ? (
            <div className="text-mini text-slate-500 py-2">No runs yet</div>
          ) : (
            <div className="space-y-0.5">
              {runs.map((r) => (
                <div key={r.run_id} className="flex items-center gap-2 py-1 text-mini">
                  <span className={`w-2 h-2 rounded-full ${
                    ["submitted", "cleaned", "no_action"].includes(r.status) ? "bg-green-400" :
                    ["ambiguous", "cleanup_failed"].includes(r.status) ? "bg-red-400" :
                    "bg-amber-400"
                  }`} />
                  <span className="text-slate-400">{r.session_id}</span>
                  <span className="text-slate-500">{r.status}</span>
                  <span className="text-slate-500">{r.order_count} orders</span>
                  <span className="flex-1" />
                  <span className="text-slate-500">{r.created_at.split("T")[0]}</span>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Alerts */}
        <section>
          <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider mb-1">Alerts</h3>
          <AlertsPanel deploymentId={deploymentId} />
        </section>
          </>
        )}
      </div>

      {/* Dialogs */}
      <DeploymentFormDialog open={showEdit} onClose={() => setShowEdit(false)} deployment={detail} />
      <OperatorActionDialog
        action={action}
        target={`${detail.name} · ${detail.broker_ref} / ${detail.account_ref}`}
        live={isLive}
        scriptId={isScript ? deploymentId : undefined}
        onConfirm={async (chosen, reason, fingerprint) => {
          if (chosen === "enable") await enableDeployment(deploymentId, reason || undefined, fingerprint);
          else await { halt: haltDeployment, disable: disableDeployment }[chosen](deploymentId, reason || undefined);
          setAuditKey((k) => k + 1);
          fetchAll.current();
        }}
        onClose={() => setAction(null)}
      />
      <ConfirmDialog
        open={showDelete}
        title="Delete Deployment"
        message={`Delete "${detail.name}"? This cannot be undone.`}
        confirmLabel="Delete"
        danger
        onConfirm={async () => {
          setActionError(null);
          try {
            await storeDeleteDeployment(deploymentId);
            setShowDelete(false);
          } catch (e) {
            setActionError(errorText(e));
          }
        }}
        onCancel={() => setShowDelete(false)}
      />
    </div>
  );
}
