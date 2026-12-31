// frontend/src/api/live.ts

import { apiGet, apiPost, apiDelete } from "./client";
import type {
  DeploymentSnapshot,
  LiveRunSummary,
  LedgerEntry,
  LiveAlert,
  EquitySnapshot,
  OperatorWorkspace,
  FaultRuleRow,
  LiveState,
  AuditEvent,
  DailyReportListing,
  DailyReport,
  PaperResults,
  AccountState,
  AccountStateDays,
  LiveOverview,
  BookPnl,
  SleevePnl,
  HeldOrderList,
  DeploymentCheck,
  TradeAnswer,
  ActionAnswer,
  LiveAccount,
  SetupState,
  LiveDays,
  NextOrders,
  LiveTrades,
  DayReport,
} from "@/types/live";

// Live mutations can take up to the backend's 120 s daemon timeout (engine
// warm-up on enable, waiting for a running cycle on disable/kill switch).
const LIVE_MUTATION = { timeoutMs: 150_000 };
// A full check reads the bars and runs the portfolio once (the backend waits 300 s); never asked twice.
const LIVE_CHECK = { timeoutMs: 310_000, retries: 0 };

// The named daemon every deployment call goes to (null: the backend's default).
let liveDaemon: string | null = null;

export function setLiveDaemon(name: string | null): void {
  liveDaemon = name;
}

/** The path with `daemon=` when a named daemon is selected. */
function d(path: string): string {
  if (!liveDaemon) return path;
  return `${path}${path.includes("?") ? "&" : "?"}daemon=${encodeURIComponent(liveDaemon)}`;
}

export async function getLiveOverview(): Promise<LiveOverview> {
  return apiGet<LiveOverview>("/live/overview");
}

export async function getBookPnl(id: string): Promise<BookPnl> {
  return apiGet<BookPnl>(d(`/live/deployments/${encodeURIComponent(id)}/pnl`));
}

export async function getSleevePnl(id: string): Promise<SleevePnl> {
  return apiGet<SleevePnl>(d(`/live/deployments/${encodeURIComponent(id)}/sleeves`));
}

export async function getDeploymentSnapshot(id: string): Promise<DeploymentSnapshot> {
  return apiGet<DeploymentSnapshot>(d(`/live/deployments/${id}/snapshot`));
}

export async function getOperatorWorkspace(id: string): Promise<OperatorWorkspace> {
  return apiGet<OperatorWorkspace>(d(`/live/deployments/${id}/operator-workspace`));
}

export async function listDeploymentRuns(
  id: string,
  limit = 20
): Promise<LiveRunSummary[]> {
  return apiGet<LiveRunSummary[]>(d(`/live/deployments/${id}/runs?limit=${limit}`));
}

export async function getDeploymentLedger(
  id: string,
  limit = 50
): Promise<LedgerEntry[]> {
  return apiGet<LedgerEntry[]>(d(`/live/deployments/${id}/ledger?limit=${limit}`));
}

export async function getDeploymentEquity(id: string): Promise<EquitySnapshot[]> {
  return apiGet<EquitySnapshot[]>(d(`/live/deployments/${id}/equity`));
}

export interface KillSwitchResult {
  active: boolean;
  disabled_deployments: number;
  /** Deployments activation could not disable; they may still be active. */
  errors: string[];
}

export async function toggleKillSwitch(active: boolean, daemon: string): Promise<KillSwitchResult> {
  return apiPost<KillSwitchResult>(`/live/kill-switch?daemon=${encodeURIComponent(daemon)}`, { active }, LIVE_MUTATION);
}

export async function listAlerts(deploymentId?: string): Promise<LiveAlert[]> {
  const qs = deploymentId ? `?deployment_id=${deploymentId}` : "";
  return apiGet<LiveAlert[]>(d(`/live/alerts${qs}`));
}

export async function acknowledgeAlert(
  alertId: string
): Promise<{ acknowledged: boolean }> {
  return apiPost<{ acknowledged: boolean }>(
    d(`/live/alerts/${alertId}/acknowledge`), undefined, LIVE_MUTATION
  );
}

export async function listAccounts(): Promise<LiveAccount[]> {
  return apiGet<LiveAccount[]>(d("/live/accounts"));
}

/** The session's script as its last Test ran it: what would start; with that answer's digest it starts. */
export async function tradeScript(sessionId: string, ask: { account?: string; money?: number; digest?: string; accept_terms?: boolean; as_the_test?: boolean }): Promise<TradeAnswer> {
  return apiPost<TradeAnswer>(d("/live/scripts/trade"), { session_id: sessionId, ...ask }, LIVE_CHECK);
}

/** What the test of a running script holds and it does not; with that answer's digest it buys that at the next open. */
export async function buyMissing(script: { name: string; account: string }, daemon: string, yes?: { digest: string; money?: number }): Promise<TradeAnswer> {
  return apiPost<TradeAnswer>(`/live/scripts/buy-missing?daemon=${encodeURIComponent(daemon)}`, { name: script.name, account: script.account, ...yes }, LIVE_CHECK);
}

/** Pause and stop without `confirm` only say what would be sold and when. */
export async function scriptAction(
  id: string, action: "pause" | "resume" | "stop" | "money", body: { confirm?: boolean; money?: number }, daemon: string,
): Promise<ActionAnswer> {
  return apiPost<ActionAnswer>(
    `/live/scripts/${encodeURIComponent(id)}/${action}?daemon=${encodeURIComponent(daemon)}`, body, LIVE_MUTATION);
}

export async function getSetup(): Promise<SetupState> {
  return apiGet<SetupState>("/live/setup");
}

/** One step of the set-up on this computer. A key goes to this app's own backend and no further. */
export async function setupStep(step: "account" | "alert" | "watch" | "start", body: Record<string, string> = {}): Promise<{ say: string }> {
  return apiPost<{ say: string }>(`/live/setup/${step}`, body, LIVE_MUTATION);
}

/** What `photontest -check SCRIPT --live` says of the session's script. It needs no PhotonLive. */
export async function checkForLive(sessionId: string): Promise<Pick<DeploymentCheck, "problems" | "script">> {
  return apiGet(`/sessions/${encodeURIComponent(sessionId)}/live-check`, LIVE_CHECK);
}

// Operator actions: the reason goes into the daemon's operator audit log.
export async function validateDeployment(id: string): Promise<DeploymentCheck> {
  return apiGet<DeploymentCheck>(d(`/live/deployments/${encodeURIComponent(id)}/validate`), LIVE_CHECK);
}

export async function enableDeployment(
  id: string,
  reason?: string,
  fingerprint?: string,
): Promise<{ enabled: boolean }> {
  return apiPost<{ enabled: boolean }>(
    d(`/live/deployments/${id}/enable`), { reason: reason ?? null, fingerprint: fingerprint ?? null }, LIVE_MUTATION);
}

export async function disableDeployment(
  id: string,
  reason?: string
): Promise<{ disabled: boolean }> {
  return apiPost<{ disabled: boolean }>(d(`/live/deployments/${id}/disable`), { reason: reason ?? null }, LIVE_MUTATION);
}

// Confirm before send (daemon spec A11): the held lists, and the person's yes or no.
export async function getHeldOrders(id: string): Promise<HeldOrderList[]> {
  return (await apiGet<{ held: HeldOrderList[] }>(d(`/live/deployments/${id}/held-orders`))).held;
}

export async function approveHeldOrders(
  id: string,
  eventId: string,
  digest: string,
  edits: Record<string, number>
): Promise<{ outcome: string; submitted_orders: number; closed_positions: number; reasons: string[] }> {
  return apiPost(d(`/live/deployments/${id}/held-orders/${encodeURIComponent(eventId)}/approve`), { digest, edits }, LIVE_MUTATION);
}

export async function rejectHeldOrders(id: string, eventId: string): Promise<HeldOrderList> {
  return apiPost<HeldOrderList>(d(`/live/deployments/${id}/held-orders/${encodeURIComponent(eventId)}/reject`), {}, LIVE_MUTATION);
}

export async function getLiveState(id: string): Promise<LiveState> {
  return apiGet<LiveState>(d(`/live/deployments/${id}/live-state`));
}

export async function getFaultTable(deploymentId: string): Promise<FaultRuleRow[]> {
  return apiGet<FaultRuleRow[]>(d(`/live/faults?deployment_id=${encodeURIComponent(deploymentId)}`));
}

export async function listAuditEvents(deploymentId?: string, limit = 100): Promise<AuditEvent[]> {
  const qs = new URLSearchParams({ limit: String(limit) });
  if (deploymentId) qs.set("deployment_id", deploymentId);
  return apiGet<AuditEvent[]>(d(`/live/audit?${qs}`));
}

export async function listDailyReports(id: string): Promise<DailyReportListing> {
  return apiGet<DailyReportListing>(d(`/live/deployments/${id}/reports`));
}

export async function getDailyReport(id: string, date: string): Promise<DailyReport> {
  return apiGet<DailyReport>(d(`/live/deployments/${id}/reports/${date}`));
}

/** Every day in money, as the server's daily report wrote it. */
export async function getDays(id: string): Promise<LiveDays> {
  return apiGet<LiveDays>(d(`/live/deployments/${encodeURIComponent(id)}/days`));
}

export async function getDay(id: string, date: string): Promise<DayReport> {
  return apiGet<DayReport>(d(`/live/deployments/${encodeURIComponent(id)}/days/${encodeURIComponent(date)}`));
}

/** The next event and the last asked orders; `ask` works them out now, and why `symbol` is not bought (it sends nothing). */
export async function getNextOrders(id: string, ask = false, symbol = ""): Promise<NextOrders> {
  const url = d(`/live/deployments/${encodeURIComponent(id)}/next${symbol ? `?symbol=${encodeURIComponent(symbol)}` : ""}`);
  return ask ? apiPost<NextOrders>(url, {}, LIVE_CHECK) : apiGet<NextOrders>(url);
}

/** Round trips and what is still open, from the server's stored fills. */
export async function getLiveTrades(id: string): Promise<LiveTrades> {
  return apiGet<LiveTrades>(d(`/live/deployments/${encodeURIComponent(id)}/trades`));
}

export async function getPaperResults(id: string): Promise<PaperResults> {
  return apiGet<PaperResults>(d(`/live/deployments/${id}/paper-results`));
}

export async function deleteDeployment(id: string): Promise<void> {
  return apiDelete(d(`/live/deployments/${id}`), LIVE_MUTATION);
}

/** The daemon's AccountState: latest recorded observations, or with `date`
 * (YYYY-MM-DD) the frozen daily digest snapshot as sent. */
export async function getAccountState(id: string, date?: string | null): Promise<AccountState> {
  const qs = date ? `?date=${encodeURIComponent(date)}` : "";
  return apiGet<AccountState>(d(`/live/deployments/${encodeURIComponent(id)}/account-state${qs}`));
}

export async function listAccountStateDays(id: string): Promise<AccountStateDays> {
  return apiGet<AccountStateDays>(d(`/live/deployments/${encodeURIComponent(id)}/account-state-days`));
}
