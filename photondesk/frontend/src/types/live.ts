// frontend/src/types/live.ts

export interface LiveStatus {
  available: boolean;
  kill_switch_active: boolean;
  deployment_count: number;
  active_deployment_count: number;
  alert_count: number;
  daemon_url: string;
}

export interface DeploymentSummary {
  deployment_id: string;
  name: string;
  portfolio_ref: string;
  broker_ref: string;
  mode: string;
  state: string;
  schedule_rule: Record<string, unknown> | string;
  tags: string[];
  last_run_at: string | null;
  last_run_status: string | null;
  created_at: string;
  updated_at: string;
  execution_path?: string;
  level?: string | null;
  next_cycle_due_at?: string | null;
}

export interface DeploymentDetail extends DeploymentSummary {
  execution_policy: Record<string, unknown>;
  risk_policy: Record<string, unknown>;
  portfolio_options: Record<string, unknown>;
  notes: string;
  account_ref: string;
}

export interface LiveRunSummary {
  run_id: string;
  deployment_id: string;
  status: string;
  session_id: string;
  order_count: number;
  created_at: string;
  finished_at: string | null;
  error_message: string | null;
  identity: Record<string, unknown>;
  cancelled_orders: number;
  closed_positions: number;
  generated_orders: number;
  submitted_orders: number;
  rejected_orders: number;
  policy_rejected_orders: number;
  ambiguous_orders: number;
  broker_dust_positions: number;
  stage_timings: Record<string, number>;
}

export interface LedgerEntry {
  entry_id: string;
  symbol: string;
  side: string;
  quantity: number;
  price: number;
  fees: number;
  strategy_name: string | null;
  filled_at: string;
  intent_key: string | null;
}

export interface LiveAlert {
  alert_id: string;
  deployment_id: string;
  alert_type: string;
  message: string;
  acknowledged: boolean;
  created_at: string;
}

export interface EquitySnapshot {
  snapshot_id: string;
  session_id: string;
  equity: number;
  cash: number | null;
  snapshot_ts: string;
}

export interface LiveRunDetail extends LiveRunSummary {
}

export interface Position {
  symbol: string;
  strategy_name: string;
  side: string;
  quantity: number;
  fill_price: number;
  entry_date: string;
  bars_held: number;
  unrealized_pnl: number | null;
}

export interface OrderLink {
  intent_key: string;
  symbol: string;
  side: string | null;
  status: string;
  client_order_id: string;
  broker_order_id: string | null;
}

export interface ScheduledTrigger {
  trigger_id: string;
  trigger_type: string;
  scheduled_time: string;
  status: string;
}

export interface DeploymentSnapshot {
  deployment: DeploymentDetail;
  positions: Position[];
}

export interface OperatorWorkspace {
  schema_version: string;
  deployment: DeploymentDetail;
  execution_state: { state: string; reason?: string } & Record<string, unknown>;
  account: {
    expected_account_ref: string;
    account: Record<string, unknown>;
    positions: Record<string, unknown>[];
    orders: Record<string, unknown>[];
  };
  latest_run: LiveRunSummary | null;
  incidents: Record<string, unknown>[];
}

// ── Phase 6: live operator screens ──────────────────────────────────────────

export type FaultLevel = "ok" | "info" | "warning" | "degraded" | "critical" | "halt";

/** One row of the daemon's fault table (photontest_live/fault_policy.py). */
export interface FaultRuleRow {
  code: string;
  level: Exclude<FaultLevel, "ok">;
  scope: string;
  response: string;
  clears: string;
  clear_rule: string;
  runbook: string;
}

export interface DeploymentIdentityPin {
  engine_release: string;
  portfolio_version: string;
  options_digest: string;
  options_digest_basis?: string;
}

export interface LossLimitState {
  limit_fraction: number;
  peak_equity: number | null;
  last_equity: number | null;
  last_equity_at: string | null;
  threshold_equity: number | null;
  drawdown_fraction: number | null;
  distance_to_limit_fraction: number | null;
  acknowledged_equity: number | null;
  halted: boolean;
}

export interface ProtectionChild {
  client_order_id: string;
  kind: string | null;
  plain: boolean;
  side: string | null;
  quantity: number | null;
  price: number | null;
}

export interface SymbolProtection {
  symbol: string;
  owner_quantity: number;
  owners: { strategy_id: string; quantity: number | null; stop_price: number | null; target_price: number | null }[];
  broker_quantity: number | null;
  drift: number | null;
  stop_required: boolean;
  /** working | pending | missing | containing | contained | not_required */
  status: string;
  order_mode: "plain" | "reduce_only" | null;
  children: ProtectionChild[];
}

export interface LiveState {
  deployment_id: string;
  state: string;
  reason: string;
  level: FaultLevel | null;
  faults: string[];
  last_cycle_completed_at: string | null;
  next_cycle_due_at: string | null;
  /** The time of the last run, when it decided nothing. An older server does not send it. */
  undecided?: string | null;
  /** What the person does about it, in the server's words: a close whose sales may not have gone out. null: nothing. */
  undecided_todo?: string | null;
  kill_switch_active: boolean;
  /** What to do about a symbol held as model_broker_drift, in the server's words. An older server does not send it. */
  differences?: { symbol: string; say: string[] }[];
  identity: DeploymentIdentityPin | null;
  identity_count: number;
  loss_limit: LossLimitState;
  protection: {
    /** full | reduce_only | keep | none (fault_policy.protection_authority) */
    authority: string;
    event_id: string | null;
    symbols: SymbolProtection[];
  };
}

export interface AuditEvent {
  event_id: number;
  timestamp: string;
  actor: string;
  action: string;
  entity_type: string | null;
  entity_id: string | null;
  details: Record<string, unknown>;
}

/** Daily live-vs-backtest report (photondesk/backend/photondesk/services/live_reports.py). */
export interface DailyReportListing {
  configured: boolean;
  directory: string | null;
  schema: string;
  reports: { date: string | null; summary?: string | null; coverage?: string | null; error?: string | null }[];
}

export interface DailyReport {
  schema: string;
  deployment_id: string;
  date: string;
  summary: string;
  status: string;
  tables: {
    cycles: { event_id: string; bar: string; replay_status: string; exact_orders: boolean; engine_pin: boolean; options_digest: boolean; dependencies: boolean }[];
    provenance: { event_id: string; engine_release: string; portfolio_version: string; options_digest: string | null; identity_status: string }[];
    coverage: { status: string; evidence: string }[];
    positions: { event_id: string; symbol: string; owner: string; model_quantity: number; live_quantity: number; status: string; live_basis: string }[];
    equity: { event_id: string; currency: string; status: string; live?: number | null; model?: number | null; delta?: number | null; live_basis?: string | null; model_cash?: number | null; live_cash?: number | null; basis?: string | null }[];
    drift: { event_id: string; cause: string; changed: boolean | null; evidence: string; output_changed?: boolean }[];
    fills: { owner: string; symbol: string; side: string; model_quantity: number; live_quantity: number; model_price: number | null; fill_price: number | null; status: string; slippage_bps: number | null; association: string }[];
    fees: { currency: string; live_fee: number; model_fee: number | null; status: string; model_basis: string }[];
    funding: { currency: string; live_amount: number; model_amount: number | null; status: string; evidence: string }[];
    slippage_samples: { fill_key: string; symbol: string; venue: string; side: string; order_type: string; quantity: number; order_quantity: number; currency: string; model_price: number | null; fill_price: number; approximate: boolean; benchmark_status: string }[];
    orders: Record<string, unknown>[];
    slippage_stats?: Record<string, unknown>[];
  };
}

/** Dollars of one day: live, the backtest and what made the gap; null is not known, never zero. */
export interface DayMoney {
  live: number | null; backtest: number | null; gap: number | null;
  carried: number | null; size: number | null; missed: number | null; price: number | null; costs: number | null;
  unexplained: number | null;
}
export interface DaySummary extends DayMoney {
  date: string; word: "OK" | "Look" | "Act"; sentence: string; why: string[]; mark: string | null;
}
export interface DayStrategy extends DayMoney { owner: string; basis: string }
export interface DayPosition extends DayMoney {
  owner: string; symbol: string;
  live_open: number | null; live_end: number | null; model_open: number | null; model_end: number | null;
}
export interface DayTrade {
  key: string; owner: string; symbol: string; side: string;
  model_quantity: number | null; model_price: number | null;
  asked: number | null; filled: number | null; fill_price: number | null;
}
/** One day file (photontest_live/ops/daily_report.py). */
export interface DayReport extends DaySummary {
  currency: string | null; notes: string[]; not_counted: string;
  strategies: DayStrategy[]; positions: DayPosition[]; trades: DayTrade[];
}
export interface LiveDays {
  days: DaySummary[];
  since_start: { date: string; live: number; backtest: number; compared: boolean }[];
}

export interface NextOrders {
  /** "Thu 24 Dec, 09:30 New York"; null when no event is planned. */
  when: string | null; due: string | null;
  /** The orders can be worked out now; else `say` tells why not. */
  can_ask: boolean; say: string;
  /** The last asked orders, while no event, fill or new version came since. */
  answer: {
    read_at: string; prices_to: string; say: string; stops: number; notes: string[];
    /** `why`: the rule with its numbers; empty when it is not known. */
    orders: { text: string; strategy: string; symbol: string; action: string; why: string }[];
    why_not: { symbol: string; lines: { strategy: string; text: string }[] } | null;
  } | null;
}

export interface ReportCost { currency: string; amount: number | null }
export interface PaperResults {
  deployment_id: string;
  /** Book P&L the live returns come from (PhotonOMS), or why there is none. */
  live_pnl?: BookPnl;
  days: {
    date: string; coverage: string | null; status: string; live_return: number | null;
    /** null on a day that waits for its data. */
    fill_groups: number | null; missed_partial_groups: number | null; mean_slippage_bps: number | null;
    fees: ReportCost[]; funding: ReportCost[]; summary: string;
  }[];
  /** Day counts of live-vs-model agreement (X-IDEA-03). */
  trust: {
    report_days: number; match_days: number; mismatch_days: number; not_proven_days: number;
    exact_replay_days: number; position_mismatch_days: number; waiting_days: number;
    /** Events that were due and did not run; null when the daemon's records cannot be read. */
    missed_runs: number | null;
    failed_reports: number; halt_days: number;
  };
  totals: {
    report_days: number; live_return: number | null; fill_groups: number;
    missed_partial_groups: number; mean_slippage_bps: number | null; fees: ReportCost[]; funding: ReportCost[];
  };
}

/**
 * AccountState (photontest_live/account_state.py, schema_version 1): one
 * stored-record projection shared by the daemon API, PhotonDesk and the daily
 * digest. PhotonDesk shows these values as they are and computes nothing.
 * Numbers are finite or null; null means unavailable, never zero. Rows whose
 * nested shape the schema leaves open keep optional fields.
 */
export interface AccountStateValue {
  value: number | null;
  currency: string | null;
  start?: string | null;
  end?: string | null;
  basis: string;
  coverage?: string;
  missing_reasons?: string[];
}

export type CurrencyAmounts = Record<string, number | null>;

export interface AccountStateFreshness {
  observed_at: string | null;
  status: string;
  missing_reasons?: string[];
  reason?: string;
  cursor?: unknown;
  coverage?: string;
}

export interface AccountStatePhysicalPosition {
  symbol: string;
  side: string | null;
  quantity: number | null;
  avg_entry_price: number | null;
  signed_notional: number | null;
  currency: string | null;
  unrealized_pnl: number | null;
  observed_at: string | null;
}

export interface AccountStateStrategyPosition {
  owner_key: string;
  strategy_id: string | null;
  symbol: string;
  quantity: number | null;
  source: string;
  observed_at: string | null;
  event_id: string | null;
}

export interface AccountStatePositionDrift {
  symbol: string;
  model_quantity: number | null;
  physical_quantity: number | null;
  residual_quantity: number | null;
  basis: string;
}

export interface AccountStateOrder {
  broker_order_id: string | null;
  client_order_id: string | null;
  surface: string | null;
  symbol: string;
  side: string | null;
  order_type: string | null;
  quantity: number | null;
  filled_quantity: number | null;
  remaining_quantity: number | null;
  limit_price: number | null;
  stop_price: number | null;
  time_in_force: string | null;
  status?: string | null;
  reduce_only: boolean | null;
  protective: boolean | null;
  observed_at: string | null;
}

/** Acknowledged or ambiguous requests since the account observation; not standing orders. */
export interface AccountStateRequest {
  id?: number | string | null;
  event_id?: string | null;
  client_order_id?: string | null;
  broker_order_id?: string | null;
  /** ack | submit_error | ambiguous */
  phase?: string | null;
  local_timestamp?: string | null;
}

export interface AccountStateFill {
  fill_key: string;
  venue_fill_id?: string | null;
  broker_order_id?: string | null;
  client_order_id?: string | null;
  symbol: string;
  side: string | null;
  quantity: number | null;
  price: number | null;
  fee?: number | null;
  fee_currency?: string | null;
  filled_at: string | null;
  realized_pnl?: number | null;
  pnl_currency?: string | null;
  /** Approximate owner allocations. */
  allocations?: {
    strategy_id?: string | null;
    sleeve_id?: string | null;
    quantity?: number | null;
    fee?: number | null;
    fee_currency?: string | null;
    realized_pnl?: number | null;
  }[];
  allocation_basis?: string;
}

export interface AccountStateFunding {
  funding_key?: string;
  symbol?: string | null;
  amount: number | null;
  currency: string | null;
  paid_at?: string | null;
}

export interface AccountStateFault {
  code: string;
  subject?: string | null;
  execution_level?: string | null;
  delivery_severity?: string | null;
  response?: string | null;
  clear_rule?: string | null;
  runbook?: string | null;
  occurred_at?: string | null;
  last_observed_at?: string | null;
  occurrence_basis?: string | null;
}

/** Stored notification delivery health per channel: outbox message counts by
 *  status (pending, retry, claimed, delivered, dead, deferred, ...) and, when
 *  recorded, the last delivery and failure times. */
export interface AccountStateChannelHealth {
  pending?: number;
  retry?: number;
  claimed?: number;
  delivered?: number;
  dead?: number;
  superseded?: number;
  deferred?: number;
  last_success?: string | null;
  last_failure?: string | null;
  last_attempt_succeeded?: boolean | null;
  last_attempt_id?: number | null;
  last_attempt_at?: string | null;
  [status: string]: number | string | boolean | null | undefined;
}

export interface AccountState {
  schema_version: number;
  snapshot_id: string;
  /** "latest" or "daily" (a frozen daily digest snapshot). */
  view: string;
  identity: {
    deployment_id: string;
    deployment_name: string | null;
    portfolio_version: string | null;
    engine_release: string | null;
    broker: string | null;
    environment: string | null;
    account_ref: string | null;
    account_id: string | null;
  };
  time: {
    generated_at: string | null;
    as_of: string | null;
    reporting_day: string | null;
    period: { start: string | null; end: string | null } | null;
    account_observed_at: string | null;
    account_event_id: string | null;
    account_snapshot_row_id?: number | null;
    model_observed_at: string | null;
    model_event_id: string | null;
    protection_observed_at: string | null;
    last_completed_cycle: string | null;
    next_due_cycle: string | null;
    since_start_at: string | null;
  };
  capital: {
    equity: number | null;
    currency: string | null;
    buying_power: number | null;
    available_margin: number | null;
    initial_margin_used: number | null;
    cash_by_currency: CurrencyAmounts;
    cash_basis: string;
  };
  exposure: {
    gross_notional: number | null;
    net_notional: number | null;
    currency: string | null;
    gross_to_equity: number | null;
    net_to_equity: number | null;
    known_gross_by_currency: CurrencyAmounts;
    known_net_by_currency: CurrencyAmounts;
    coverage: string;
    missing_reasons: string[];
  };
  physical_positions: AccountStatePhysicalPosition[];
  strategy_positions: AccountStateStrategyPosition[];
  position_drift: AccountStatePositionDrift[];
  standing_orders: AccountStateOrder[];
  subsequent_requests: AccountStateRequest[];
  protection: {
    event_id: string | null;
    observed_at: string | null;
    basis: string;
    authority?: string | null;
    symbols: SymbolProtection[];
  };
  activity: {
    fills: AccountStateFill[];
    funding: AccountStateFunding[];
    fees_by_currency: CurrencyAmounts;
    funding_by_currency: CurrencyAmounts;
    coverage: string;
    missing_reasons: string[];
    operator_actions: { event_id?: number | string | null; timestamp?: string; actor?: string; action?: string; reason?: string | null }[];
  };
  pnl: {
    day: AccountStateValue;
    since_start: AccountStateValue;
    broker_unrealized: AccountStateValue;
    broker_realized: AccountStateValue;
    recorded_realized_by_currency: CurrencyAmounts;
    fees_by_currency: CurrencyAmounts;
    funding_by_currency: CurrencyAmounts;
    equity_change: AccountStateValue;
  };
  execution: { state: string | null; reason: string | null; kill_switch: boolean | null };
  faults: AccountStateFault[];
  drift: { date: string | null; status: string | null; summary: string | null; tables?: Record<string, unknown> };
  freshness: {
    account: AccountStateFreshness;
    model: AccountStateFreshness;
    protection: AccountStateFreshness;
    report: AccountStateFreshness;
    fill: AccountStateFreshness;
    funding: AccountStateFreshness;
    missing_reasons: string[];
    fills_after_account_observation: boolean | null;
  };
  delivery: { channels: Record<string, AccountStateChannelHealth>; basis: string };
}

export interface AccountStateDays {
  configured: boolean;
  days: string[];
}

/** A named PhotonTest live daemon PhotonDesk reads (`PHOTONDESK_LIVE_DAEMONS`). */
export interface LiveDaemon {
  name: string;
  url: string;
  /** A PhotonOMS is configured: day P&L of its books can be shown. */
  photonoms: boolean;
}

export interface PnlFigure {
  value: number | null;
  /** Fraction: of start-of-day equity (day) or of allocated capital (since start). */
  pct: number | null;
}

export interface BookPnlDay {
  session: string; live: boolean; equity: number | null; capital: number | null;
  day_pnl: number | null; net_pnl: number | null; fees: number | null; day_return: number | null;
}

/** Day and since-start P&L of a deployment's book; `available` false keeps the reason. */
export interface BookPnl {
  available: boolean;
  reason: string | null;
  source: string | null;
  book?: string;
  currency?: string;
  session?: string;
  live?: boolean;
  equity?: number | null;
  capital?: number | null;
  day?: PnlFigure;
  day_net?: PnlFigure;
  fees_day?: number | null;
  since_start?: PnlFigure;
  unmarked?: string[];
  basis?: string;
  history?: BookPnlDay[];
}

export interface OverviewDeployment {
  deployment_id: string; name: string; mode: string; state: string; broker_ref: string;
  level: string | null; last_run_at: string | null; last_run_status: string | null;
  next_cycle_due_at: string | null; pnl: BookPnl;
}

/** One broker account of PhotonLive; `free` is the money no script has. */
export interface LiveAccount {
  ref: string; kind: "paper" | "real"; broker: string; number: string;
  connected: boolean; ready: boolean; say: string; value: number | null; free: number | null;
}

export type ScriptAction = "trade" | "pause" | "resume" | "stop" | "money" | "orders";

/** One script that trades, or traded. Every sentence is the server's. */
export interface LiveScript {
  id: string; name: string; account: string; kind: "paper" | "real";
  state: "running" | "paused" | "stopping" | "stopped" | "needs_you";
  headline: string; detail: string; todo: string;
  next_at: string | null; next_say: string;
  money: number | null; value: number | null; day_change: number | null;
  holds: { symbol: string; shares: number; value: number | null }[];
  can: ScriptAction[];
  /** It runs from a config file, not from "Trade" (PhotonDesk's own mark). */
  book?: boolean;
}

export interface OverviewDaemon {
  name: string; url: string; available: boolean; error: string | null;
  /** It is there and works, for example it starts a script. */
  busy?: boolean;
  /** It runs and answered with a fault of its own. */
  faulty?: boolean;
  kill_switch_active: boolean | null;
  accounts: LiveAccount[]; scripts: LiveScript[];
  /** What runs on a PhotonLive that is too old to list its scripts. */
  deployments: OverviewDeployment[];
  /** When it answered last (kept by the store: the rows are then of that moment). */
  answeredAt?: number | null;
}

export interface LiveOverview { daemons: OverviewDaemon[] }

/** What "Trade" says before anything starts. The same request sent again with its digest starts exactly this. */
export interface TradeAnswer {
  problems: DeploymentCheck["problems"];
  name?: string;
  account?: string;
  /** The running script, once there is one. */
  id?: string | null;
  /** false: it trades already, and `changes` is what this text changes. */
  new?: boolean;
  changes?: string[];
  trades: Record<string, string[]>;
  /** What to read before the yes: rows of a label and its text, then short sentences. */
  summary?: [string, string][];
  notes: string[];
  /** For who wants to know more. */
  details?: string[];
  money?: number | null;
  free?: number | null;
  digest?: string;
  started?: boolean;
  /** What its test holds now and the script would not, in shares for this money. */
  test_holds?: { symbol: string; shares: number }[];
  /** Real money only: it needs the person's yes to the terms once. */
  terms?: { accepted: boolean; say: string; link: string };
  /** PhotonLive does not answer: this is about the script alone. */
  alone?: boolean;
}

/** What a pause or a stop would do (`confirm` false), or did. */
export interface ActionAnswer {
  say: string;
  sells?: { symbol: string; shares: number }[];
}

/** Whether a broker can be connected from this window, and which accounts are saved here. */
export type AccountKind = "paper" | "real" | "ibkr_paper" | "ibkr_real";
/** `phone` and `watch`: only the host of a saved address, "" for none. */
export interface SetupState { here: boolean; elsewhere: string; accounts: AccountKind[]; phone: string; watch: string }

export interface SleeveSymbol {
  symbol: string; quantity: number; model_quantity: number | null; avg_cost: number | null;
  mark: number | null; unrealized: number | null; realized: number; fees: number;
  today: number | null; today_basis: string | null; since_start: number | null;
  fills: number; fills_today: number;
}

export interface SleeveRow {
  sleeve: string; positions: number; gross_value: number;
  today: number | null; today_pct: number | null; today_reasons: string[];
  since_start: number | null; since_start_pct: number | null;
  realized: number; unrealized: number | null; fees: number;
  trades: number; trades_today: number; symbols: SleeveSymbol[];
}

/** Per-sleeve P&L computed from fill allocations and the daemon's marks. */
export interface SleevePnl {
  deployment_id: string; currency: string | null; basis: string; day_start: string | null;
  marks_observed_at: string | null; model_observed_at: string | null; capital: number | null;
  sleeves: SleeveRow[]; skipped_fills: number; fill_count: number; other_fee_currencies: string[];
  book: BookPnl;
  check: { sleeves_since_start: number | null; book_since_start: number | null; residual: number | null; basis: string };
}

/** A confirm-before-send held list (daemon spec A11): every buy and sell of one run, waiting
 * for a person's yes. Only `editable` orders (they add exposure) can be lowered or dropped. */
export interface HeldOrderItem {
  id: string;
  kind: "reduce" | "order";
  symbol: string;
  side: string;
  quantity: number;
  order_type: string;
  limit_price?: number | null;
  stop_price?: number | null;
  editable: boolean;
}

export interface HeldOrderList {
  event_id: string;
  event?: { execution_boundary?: string };
  status: string;
  approvable: boolean;
  deadline: string;
  digest: string;
  items: HeldOrderItem[];
}

/** Everything that keeps a deployment from starting; for a script also what it would trade. */
export interface DeploymentCheck {
  /** `fix_text`: the whole script file with this put right, to be tested again. */
  problems: { where: string; problem: string; fix: string; fix_text?: string }[];
  warnings: string[];
  script: { fingerprint: string; trades?: Record<string, string[]>; changes?: string[]; notes?: string[] } | null;
}

/** A live book's trades, one per round trip; what the server does not know is null in the row and named in `notes`. */
export interface LiveTrades {
  columns: string[];
  rows: Record<string, string | number | null>[];
  notes: string[];
}
