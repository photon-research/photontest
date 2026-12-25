// Positions tab: the daemon's AccountState, the one stored-record snapshot the
// daily digest messages are rendered from. Latest mode refreshes every poll; a
// dated snapshot is the frozen digest as sent. Every number and status comes
// from the snapshot as it is: this panel computes no exposure, PnL, cost total,
// fault severity or ownership. null means unavailable and never shows as zero.
// In latest mode, day and since-start PnL come from the book's broker when it
// proves them (PhotonOMS day rows, via the backend's /pnl); otherwise the
// snapshot's NOT_PROVEN figures stay, with the reason.

import { useEffect, useState, type ReactNode } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import * as api from "@/api/live";
import type {
  AccountState,
  AccountStateFault,
  AccountStateFill,
  AccountStateFreshness,
  AccountStateFunding,
  AccountStateOrder,
  AccountStatePhysicalPosition,
  AccountStatePositionDrift,
  AccountStateRequest,
  AccountStateStrategyPosition,
  AccountStateValue,
  BookPnl,
  CurrencyAmounts,
} from "@/types/live";
import { Card, PROTECTION_COLUMNS, Row } from "./LiveStatusPanel";
import { DASH, LevelBadge, PnlCell, errorText, fmtNum, fmtPnl, fmtTime } from "./liveFormat";

/** The AccountState schema this panel was built against. */
export const ACCOUNT_STATE_SCHEMA_VERSION = 1;

const OK_STATUSES = new Set(["observed", "complete", "match", "ok", "fresh"]);
const isOk = (status: string | null | undefined) => !!status && OK_STATUSES.has(status.toLowerCase());

function statusClass(status: string | null | undefined): string {
  const s = (status ?? "").toLowerCase();
  if (OK_STATUSES.has(s)) return "text-green-400";
  if (s === "mismatch" || s === "failed" || s === "error" || s === "dead") return "text-red-400 font-semibold";
  return "text-amber-300";
}

export function StatusText({ status }: { status: string | null | undefined }) {
  return <span className={statusClass(status)}>{status ?? "unavailable"}</span>;
}

export function Unavailable({ why }: { why?: string }) {
  return <span className="italic text-slate-500">unavailable{why ? ` (${why})` : ""}</span>;
}

// Up to 8 decimals: native crypto wallet balances (e.g. 0.0412 BNB) must not round away.
const fmtAmount = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 8 });

/** A number in its native currency, or "unavailable". */
export function Amount({ value, currency }: { value: number | null | undefined; currency?: string | null }) {
  if (value === null || value === undefined || !Number.isFinite(value)) return <Unavailable />;
  return <span className="font-mono">{fmtAmount(value)}{currency ? ` ${currency}` : ""}</span>;
}

const fmtFraction = (v: number | null | undefined) =>
  v === null || v === undefined || !Number.isFinite(v) ? null : `${(v * 100).toFixed(2)}%`;

/** Per-currency amounts; an empty map is "none recorded", not zero. */
function ByCurrency({ amounts, empty = "none recorded" }: { amounts: CurrencyAmounts | null | undefined; empty?: string }) {
  const entries = Object.entries(amounts ?? {});
  if (entries.length === 0) return <span className="text-slate-500">{empty}</span>;
  return (
    <span className="space-x-3">
      {entries.map(([currency, value]) => (
        <span key={currency}><Amount value={value} currency={currency} /></span>
      ))}
    </span>
  );
}

function Reasons({ reasons }: { reasons: string[] | null | undefined }) {
  if (!reasons || reasons.length === 0) return null;
  return (
    <ul className="mt-0.5 list-disc pl-4 text-micro text-slate-500">
      {reasons.map((reason) => <li key={reason}>{reason}</li>)}
    </ul>
  );
}

const span = (start: string | null | undefined, end: string | null | undefined) =>
  start || end ? `${fmtTime(start)} → ${fmtTime(end)}` : null;

/** Total PnL figure: a value only with full coverage, else an explicit "not proven". */
function TotalPnl({ label, pnl }: { label: string; pnl: AccountStateValue }) {
  const proven = pnl.value !== null && Number.isFinite(pnl.value);
  return (
    <div className="py-1">
      <div className="flex gap-2 text-mini">
        <span className="w-36 flex-shrink-0 text-slate-500">{label}</span>
        <span className="min-w-0 text-slate-200">
          {proven ? <Amount value={pnl.value} currency={pnl.currency} /> : (
            <span className="font-semibold text-amber-300">Not known</span>
          )}
        </span>
      </div>
      <div className="ml-38 pl-0.5 text-micro text-slate-500" title={`${pnl.basis} · ${text(pnl.coverage)}`}>
        {span(pnl.start, pnl.end)}
        <Reasons reasons={pnl.missing_reasons} />
      </div>
    </div>
  );
}

/** Day and since-start PnL the broker proves (PhotonOMS book day rows). */
function BookPnlRows({ book }: { book: BookPnl }) {
  const currency = book.currency ?? null;
  return (
    <div className="py-1" data-testid="book-pnl">
      <Row label={`Day${book.live ? "" : " (last session)"}`} value={
        <><PnlCell value={book.day?.value} pct={book.day?.pct ?? null} currency={currency} />
          <span className="ml-2 text-micro text-slate-500">session {book.session}</span></>} />
      <Row label="Day net of est. dividends" value={<PnlCell value={book.day_net?.value} pct={book.day_net?.pct ?? null} currency={currency} />} />
      <Row label="Since start" value={<PnlCell value={book.since_start?.value} pct={book.since_start?.pct ?? null} currency={currency} />} />
      <Row label="Book equity / capital" value={
        <span className="font-mono">{fmtPnl(book.equity).replace("+", "")} / {fmtPnl(book.capital).replace("+", "")} {currency}</span>} />
      {book.unmarked && book.unmarked.length > 0 && (
        <div className="text-micro text-amber-300">Unmarked in the book (equity may be incomplete): {book.unmarked.join(", ")}</div>
      )}
      <div className="ml-38 pl-0.5 text-micro text-slate-500">Source: PhotonOMS book {book.book}. {book.basis}</div>
    </div>
  );
}

function Component({ label, value }: { label: string; value: AccountStateValue }) {
  return (
    <Row
      label={label}
      value={
        <span title={value.basis}><Amount value={value.value} currency={value.currency} /></span>
      }
    />
  );
}

/** Whether a list or a sum has everything in it. */
const Complete = ({ status }: { status: string | null | undefined }) => (
  <span title={status ?? undefined} className={isOk(status) ? "text-slate-200" : "text-amber-300"}>{isOk(status) ? "yes" : "not known"}</span>
);

/** An empty list is a fact only when its source was observed; otherwise say why it is unknown. */
function EmptyOrUnavailable({ freshness, empty, what }: { freshness: AccountStateFreshness | undefined; empty: string; what: string }) {
  if (freshness && isOk(freshness.status)) {
    return <div className="text-mini text-slate-500">{empty}</div>;
  }
  const reasons = [...(freshness?.missing_reasons ?? []), ...(freshness?.reason ? [freshness.reason] : [])];
  return (
    <div className="text-mini text-amber-300">
      {what}: <span title={freshness?.status}>not known</span>
      <Reasons reasons={reasons} />
    </div>
  );
}

const qty = (v: number | null | undefined) => fmtNum(v ?? null, 8);
const price = (v: number | null | undefined) => fmtNum(v ?? null, 6);
const text = (v: string | number | boolean | null | undefined) =>
  v === null || v === undefined || v === "" ? DASH : String(v);

const PHYSICAL_COLUMNS: DataColumn<AccountStatePhysicalPosition>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol, className: "font-medium" },
  { key: "side", label: "Side", align: "left", text: (r) => text(r.side) },
  { key: "qty", label: "Quantity", value: (r) => r.quantity, text: (r) => qty(r.quantity) },
  { key: "entry", label: "Average price", value: (r) => r.avg_entry_price, text: (r) => price(r.avg_entry_price) },
  { key: "notional", label: "Value", title: "Quantity times price; minus for a short", value: (r) => r.signed_notional, text: (r) => fmtNum(r.signed_notional, 2) },
  { key: "ccy", label: "Currency", align: "left", text: (r) => text(r.currency) },
  { key: "upnl", label: "Open profit", value: (r) => r.unrealized_pnl, text: (r) => fmtNum(r.unrealized_pnl, 2) },
  { key: "at", label: "Read at", align: "left", text: (r) => fmtTime(r.observed_at), className: "text-slate-500" },
];

const STRATEGY_COLUMNS: DataColumn<AccountStateStrategyPosition>[] = [
  { key: "owner", label: "Strategy", align: "left", text: (r) => r.owner_key, className: "font-medium",
    render: (r) => <span title={`Strategy id: ${text(r.strategy_id)}`}>{r.owner_key}</span> },
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol },
  { key: "qty", label: "The book counts", value: (r) => r.quantity, text: (r) => qty(r.quantity) },
  { key: "at", label: "Counted at", align: "left", text: (r) => fmtTime(r.observed_at), className: "text-slate-500",
    render: (r) => <span title={`${r.source} · run ${text(r.event_id)}`}>{fmtTime(r.observed_at)}</span> },
];

const DRIFT_COLUMNS: DataColumn<AccountStatePositionDrift>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol, className: "font-medium" },
  { key: "model", label: "The book counts", value: (r) => r.model_quantity, text: (r) => qty(r.model_quantity) },
  { key: "physical", label: "The broker holds", value: (r) => r.physical_quantity, text: (r) => qty(r.physical_quantity) },
  {
    key: "residual", label: "Difference", value: (r) => r.residual_quantity, text: (r) => qty(r.residual_quantity),
    render: (r) => <span title={r.basis} className={r.residual_quantity ? "text-amber-300" : ""}>{qty(r.residual_quantity)}</span>,
  },
];

const ORDER_COLUMNS: DataColumn<AccountStateOrder>[] = [
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol, className: "font-medium" },
  { key: "side", label: "Side", align: "left", text: (r) => text(r.side) },
  { key: "type", label: "Type", align: "left", text: (r) => text(r.order_type) },
  { key: "qty", label: "Quantity", value: (r) => r.quantity, text: (r) => qty(r.quantity) },
  { key: "filled", label: "Filled", value: (r) => r.filled_quantity, text: (r) => qty(r.filled_quantity) },
  { key: "remaining", label: "Remaining", value: (r) => r.remaining_quantity, text: (r) => qty(r.remaining_quantity) },
  { key: "limit", label: "Limit", value: (r) => r.limit_price, text: (r) => price(r.limit_price) },
  { key: "stop", label: "Stop", value: (r) => r.stop_price, text: (r) => price(r.stop_price) },
  { key: "tif", label: "Valid", align: "left", text: (r) => text(r.time_in_force) },
  { key: "status", label: "Status", align: "left", text: (r) => text(r.status) },
  {
    key: "flags", label: "Kind", align: "left",
    text: (r) => [r.surface, r.protective ? "protective" : null, r.reduce_only ? "reduce-only" : null].filter(Boolean).join(", ") || DASH,
  },
  { key: "ids", label: "Broker / client id", align: "left", text: (r) => `${text(r.broker_order_id)} / ${text(r.client_order_id)}`, className: "text-slate-500" },
];

const REQUEST_COLUMNS: DataColumn<AccountStateRequest>[] = [
  { key: "at", label: "Recorded", align: "left", text: (r) => fmtTime(r.local_timestamp) },
  { key: "phase", label: "Outcome", align: "left", text: (r) => text(r.phase), className: "text-amber-300" },
  { key: "client", label: "Client id", align: "left", text: (r) => text(r.client_order_id) },
  { key: "broker", label: "Broker id", align: "left", text: (r) => text(r.broker_order_id), className: "text-slate-500" },
  { key: "event", label: "Run", align: "left", text: (r) => text(r.event_id), className: "text-slate-500" },
];

const FILL_COLUMNS: DataColumn<AccountStateFill>[] = [
  { key: "at", label: "Filled", align: "left", text: (r) => fmtTime(r.filled_at) },
  { key: "symbol", label: "Symbol", align: "left", text: (r) => r.symbol, className: "font-medium" },
  { key: "side", label: "Side", align: "left", text: (r) => text(r.side) },
  { key: "qty", label: "Quantity", value: (r) => r.quantity, text: (r) => qty(r.quantity) },
  { key: "price", label: "Price", value: (r) => r.price, text: (r) => price(r.price) },
  { key: "fee", label: "Fee", value: (r) => r.fee ?? null, text: (r) => `${fmtNum(r.fee ?? null, 6)}${r.fee_currency ? ` ${r.fee_currency}` : ""}` },
  {
    key: "rpnl", label: "Profit", value: (r) => r.realized_pnl ?? null,
    text: (r) => `${fmtNum(r.realized_pnl ?? null, 2)}${r.realized_pnl != null && r.pnl_currency ? ` ${r.pnl_currency}` : ""}`,
  },
  {
    key: "owners", label: "Strategies", title: "Shares of a fill are split by the book's own count", align: "left",
    text: (r) => (r.allocations ?? []).map((o) => `${o.strategy_id ?? o.sleeve_id ?? "?"} ${qty(o.quantity)}`).join(", ") || DASH,
    className: "text-slate-400",
  },
  { key: "order", label: "Order", align: "left", text: (r) => text(r.broker_order_id ?? r.client_order_id), className: "text-slate-500" },
];

const FUNDING_COLUMNS: DataColumn<AccountStateFunding>[] = [
  { key: "at", label: "Paid", align: "left", text: (r) => fmtTime(r.paid_at) },
  { key: "symbol", label: "Symbol", align: "left", text: (r) => text(r.symbol) },
  { key: "amount", label: "Amount", value: (r) => r.amount, text: (r) => fmtNum(r.amount, 6) },
  { key: "ccy", label: "Currency", align: "left", text: (r) => text(r.currency) },
];

const FAULT_COLUMNS: DataColumn<AccountStateFault>[] = [
  { key: "code", label: "Code", align: "left", text: (r) => `${r.code}${r.subject ? `:${r.subject}` : ""}`, className: "font-mono" },
  { key: "level", label: "Level", align: "left", text: (r) => text(r.execution_level), render: (r) => (r.execution_level ? <LevelBadge level={r.execution_level} /> : DASH) },
  { key: "severity", label: "Alert severity", align: "left", text: (r) => text(r.delivery_severity) },
  { key: "response", label: "Response", align: "left", text: (r) => text(r.response), className: "whitespace-normal!" },
  { key: "clear", label: "Clears by", align: "left", text: (r) => text(r.clear_rule) },
  { key: "runbook", label: "Runbook", align: "left", text: (r) => text(r.runbook), className: "whitespace-normal! text-slate-400" },
  { key: "since", label: "Since", align: "left", text: (r) => fmtTime(r.occurred_at) },
  { key: "seen", label: "Last seen", align: "left", text: (r) => fmtTime(r.last_observed_at) },
];

const DELIVERY_COUNT_FIELDS = ["pending", "retry", "claimed", "delivered", "dead", "superseded", "deferred"] as const;

const FRESHNESS_ROWS: { key: "account" | "model" | "protection" | "report" | "fill" | "funding"; label: string }[] = [
  { key: "account", label: "Account (broker)" },
  { key: "model", label: "Model positions" },
  { key: "protection", label: "Protection" },
  { key: "report", label: "Daily report" },
  { key: "fill", label: "Fill collection" },
  { key: "funding", label: "Funding collection" },
];

function SnapshotView({ state, book }: { state: AccountState; book?: BookPnl | null }) {
  const { identity: id, time, capital, exposure, pnl, activity, freshness, protection } = state;
  const daily = state.view === "daily";
  return (
    <div className="space-y-3">
      {freshness.fills_after_account_observation && (
        <div className="mt-1 text-mini text-amber-300">
          Something was filled after the broker was read: the positions and orders below are older than that.
        </div>
      )}

      <Card title="Positions at the broker">
        <div className="mb-1 text-micro text-slate-500">As the broker said at {fmtTime(time.account_observed_at)}.</div>
        {state.physical_positions.length === 0 ? (
          <EmptyOrUnavailable freshness={freshness.account} what="Positions at the broker" empty="No open positions." />
        ) : (
          <DataTable columns={PHYSICAL_COLUMNS} rows={state.physical_positions} rowKey={(r) => r.symbol} ariaLabel="Physical positions" />
        )}
      </Card>

      <Card title="Positions of each strategy">
        <div className="mb-1 text-micro text-slate-500">
          By the book's own count. Two strategies can hold the same symbol against each other.
        </div>
        {state.strategy_positions.length === 0 ? (
          <EmptyOrUnavailable freshness={freshness.model} what="Positions of each strategy" empty="No strategy holds anything." />
        ) : (
          <DataTable columns={STRATEGY_COLUMNS} rows={state.strategy_positions} rowKey={(r) => `${r.owner_key}:${r.symbol}`} ariaLabel="Strategy positions" />
        )}
        {state.position_drift.length > 0 && (
          <div className="mt-2">
            <div className="mb-1 text-mini text-slate-400">The book against the broker</div>
            <DataTable columns={DRIFT_COLUMNS} rows={state.position_drift} rowKey={(r) => r.symbol} ariaLabel="Model vs physical positions" />
          </div>
        )}
      </Card>

      <Card title="Open orders at the broker">
        <div className="mb-1 text-micro text-slate-500">As the broker said at {fmtTime(time.account_observed_at)}.</div>
        {state.standing_orders.length === 0 ? (
          <EmptyOrUnavailable freshness={freshness.account} what="Open orders" empty="No open orders." />
        ) : (
          <DataTable columns={ORDER_COLUMNS} rows={state.standing_orders} rowKey={(r) => `${r.surface}:${r.broker_order_id ?? r.client_order_id}`} ariaLabel="Standing orders" />
        )}
        {state.subsequent_requests.length > 0 && (
          <div className="mt-2">
            <div className="mb-1 text-mini text-amber-200/80">Orders sent after that; the broker has not listed them yet</div>
            <DataTable columns={REQUEST_COLUMNS} rows={state.subsequent_requests} rowKey={(r) => `${r.id ?? ""}:${r.client_order_id ?? ""}:${r.phase ?? ""}:${r.local_timestamp ?? ""}`} ariaLabel="Requests after the observation" />
          </div>
        )}
      </Card>

      <Card title="Stops">
        <div className="mb-1 text-micro text-slate-500" title={`${protection.basis} · run ${text(protection.event_id)}`}>
          As last stored at {fmtTime(protection.observed_at)}.
        </div>
        {protection.symbols.length === 0 ? (
          <EmptyOrUnavailable freshness={freshness.protection} what="Stops" empty="No position needs a stop." />
        ) : (
          <DataTable columns={PROTECTION_COLUMNS} rows={protection.symbols} rowKey={(r) => r.symbol} ariaLabel="Account protection" />
        )}
      </Card>

      <div className="grid gap-3 md:grid-cols-2">
        <Card title="Capital">
          <Row label="Equity" value={<Amount value={capital.equity} currency={capital.currency} />} />
          <Row label="Buying power" value={<Amount value={capital.buying_power} currency={capital.currency} />} />
          <Row label="Available margin" value={<Amount value={capital.available_margin} currency={capital.currency} />} />
          <Row label="Initial margin used" value={<Amount value={capital.initial_margin_used} currency={capital.currency} />} />
          <Row label="Cash" value={<span title={capital.cash_basis}><ByCurrency amounts={capital.cash_by_currency} empty="none recorded" /></span>} />
        </Card>
        <Card title="Exposure">
          <Row label="All positions together" value={<Amount value={exposure.gross_notional} currency={exposure.currency} />} />
          <Row label="Long minus short" value={<Amount value={exposure.net_notional} currency={exposure.currency} />} />
          <Row label="Together / equity" value={fmtFraction(exposure.gross_to_equity) ?? <Unavailable />} />
          <Row label="Net / equity" value={fmtFraction(exposure.net_to_equity) ?? <Unavailable />} />
          <Row label="Together, by currency" value={<ByCurrency amounts={exposure.known_gross_by_currency} />} />
          <Row label="Net, by currency" value={<ByCurrency amounts={exposure.known_net_by_currency} />} />
          <Row label="All prices known" value={<Complete status={exposure.coverage} />} />
          <Reasons reasons={exposure.missing_reasons} />
          <div className="mt-1 text-micro text-slate-500">The margin used and the size of the positions are two different numbers.</div>
        </Card>
      </div>

      <Card title="Profit">
        {book?.available ? <BookPnlRows book={book} /> : (
          <>
            <TotalPnl label="Day" pnl={pnl.day} />
            <TotalPnl label="Since start" pnl={pnl.since_start} />
            {book && !book.available && book.reason && (
              <div className="text-micro text-slate-500">Broker P&L unavailable: {book.reason}</div>
            )}
          </>
        )}
        <div className="my-1 border-t border-slate-800" />
        <Component label="Open profit (broker)" value={pnl.broker_unrealized} />
        <Component label="Closed profit (broker)" value={pnl.broker_realized} />
        <Row label="Closed profit (fills)" value={<ByCurrency amounts={pnl.recorded_realized_by_currency} />} />
        <Row label="Fees" value={<ByCurrency amounts={pnl.fees_by_currency} />} />
        <Row label="Funding" value={<ByCurrency amounts={pnl.funding_by_currency} />} />
        <div className="my-1 border-t border-slate-800" />
        <Row
          label="Equity change"
          value={
            <>
              <Amount value={pnl.equity_change.value} currency={pnl.equity_change.currency} />
              <span className="ml-2 text-micro text-slate-500" title={pnl.equity_change.basis}>
                {span(pnl.equity_change.start, pnl.equity_change.end)}
              </span>
            </>
          }
        />
        <Reasons reasons={pnl.equity_change.missing_reasons} />
      </Card>

      <Card title={daily ? "Activity on the reporting day" : "Today's activity"}>
        <Row label="All fills are here" value={<Complete status={activity.coverage} />} />
        <Reasons reasons={activity.missing_reasons} />
        <Row label="Fees" value={<ByCurrency amounts={activity.fees_by_currency} />} />
        <Row label="Funding" value={<ByCurrency amounts={activity.funding_by_currency} />} />
        <div className="mt-2 mb-1 text-mini text-slate-400">Fills</div>
        {activity.fills.length === 0 ? (
          <div className={`text-mini ${isOk(activity.coverage) ? "text-slate-500" : "text-amber-300"}`}>
            No fills stored.{!isOk(activity.coverage) && " Whether there were any is not known."}
          </div>
        ) : (
          <DataTable columns={FILL_COLUMNS} rows={activity.fills} rowKey={(r) => r.fill_key} ariaLabel="Fills" />
        )}
        {activity.funding.length > 0 && (
          <div className="mt-2">
            <div className="mb-1 text-mini text-slate-400">Funding payments</div>
            <DataTable columns={FUNDING_COLUMNS} rows={activity.funding} rowKey={(r) => `${r.funding_key ?? ""}:${r.symbol ?? ""}:${r.paid_at ?? ""}`} ariaLabel="Funding payments" />
          </div>
        )}
        {activity.operator_actions.length > 0 && (
          <div className="mt-2">
            <div className="mb-1 text-mini text-slate-400">What people did</div>
            <ul className="space-y-0.5">
              {activity.operator_actions.map((a, i) => (
                <li key={i} className="text-mini text-slate-300">
                  {fmtTime(a.timestamp)} · {text(a.actor)} · {text(a.action)}{a.reason ? ` · ${a.reason}` : ""}
                </li>
              ))}
            </ul>
          </div>
        )}
      </Card>

      <details>
        <summary className="cursor-pointer text-mini font-semibold text-slate-400">Where these numbers come from</summary>
        <div className="mt-2 space-y-3">
      <div className="grid gap-3 md:grid-cols-2">
        <Card title="Identity">
          <Row label="Deployment" value={`${id.deployment_name ?? DASH} (${id.deployment_id})`} />
          <Row label="Broker" value={`${text(id.broker)} · ${text(id.environment)}`} />
          <Row label="Account" value={`${text(id.account_id)} · ref ${text(id.account_ref)}`} mono />
          <Row label="Portfolio version" value={text(id.portfolio_version)} mono />
          <Row label="Engine release" value={text(id.engine_release)} mono />
          <Row label="Snapshot" value={`${state.snapshot_id} · schema ${state.schema_version}`} mono />
        </Card>
        <Card title="Time">
          {daily && <Row label="Reporting day (UTC)" value={<span className="font-semibold">{text(time.reporting_day)}</span>} />}
          {time.period && <Row label="Period" value={span(time.period.start, time.period.end)} />}
          <Row label={daily ? "Frozen at" : "Generated at"} value={fmtTime(time.generated_at)} />
          <Row label="Account observed" value={<>{fmtTime(time.account_observed_at)}{time.account_event_id && <span className="text-slate-500"> · {time.account_event_id}</span>}</>} />
          <Row label="Model observed" value={<>{fmtTime(time.model_observed_at)}{time.model_event_id && <span className="text-slate-500"> · {time.model_event_id}</span>}</>} />
          <Row label="Protection observed" value={fmtTime(time.protection_observed_at)} />
          <Row label="Last completed cycle" value={fmtTime(time.last_completed_cycle)} />
          <Row label="Next cycle due" value={fmtTime(time.next_due_cycle)} />
          <Row label="Since-start anchor" value={fmtTime(time.since_start_at)} />
        </Card>
      </div>

      <Card title="Freshness">
        <table className="w-full text-mini" aria-label="Freshness">
          <thead>
            <tr className="text-slate-500 border-b border-slate-800">
              <th className="text-left py-1 px-1 font-normal">Source</th>
              <th className="text-left py-1 px-1 font-normal">Observed</th>
              <th className="text-left py-1 px-1 font-normal">Status</th>
              <th className="text-left py-1 px-1 font-normal">Notes</th>
            </tr>
          </thead>
          <tbody>
            {FRESHNESS_ROWS.map(({ key, label }) => {
              const row = freshness[key];
              const notes = [...(row?.missing_reasons ?? []), ...(row?.reason ? [row.reason] : []),
                ...(row?.coverage ? [`history coverage ${row.coverage}`] : [])];
              return (
                <tr key={key} className="border-b border-slate-800/50 text-slate-300">
                  <td className="py-1 px-1">{label}</td>
                  <td className="py-1 px-1">{fmtTime(row?.observed_at)}</td>
                  <td className="py-1 px-1"><StatusText status={row?.status} /></td>
                  <td className="py-1 px-1 text-slate-500">{notes.join("; ") || DASH}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <Reasons reasons={freshness.missing_reasons} />
      </Card>

      <Card title="Faults">
        <Row
          label="Execution"
          value={
            <span className={state.execution.state === "halted" ? "text-red-400 font-semibold" : state.execution.state === "active" ? "text-green-400" : "text-slate-300"}>
              {text(state.execution.state).toUpperCase()}{state.execution.reason ? ` · ${state.execution.reason}` : ""}
            </span>
          }
        />
        <Row
          label="Kill switch"
          value={state.execution.kill_switch === null ? <Unavailable /> : state.execution.kill_switch ? <span className="text-red-400 font-semibold">ON</span> : "off"}
        />
        <div className="mt-2">
          {state.faults.length === 0 ? (
            <div className="text-mini text-slate-500">No faults in the last stored result.</div>
          ) : (
            <DataTable columns={FAULT_COLUMNS} rows={state.faults} rowKey={(r) => `${r.code}:${r.subject ?? ""}`} ariaLabel="Faults (last stored result)" />
          )}
        </div>
      </Card>

      <div className="grid gap-3 md:grid-cols-2">
        <Card title="Daily comparison (drift)">
          {state.drift.date ? (
            <>
              <Row label="Report day" value={state.drift.date} />
              <Row label="Status" value={<StatusText status={state.drift.status} />} />
              <div className="text-mini text-slate-400">{state.drift.summary}</div>
              <div className="mt-1 text-micro text-slate-500">Today shows this report in full, under Details.</div>
            </>
          ) : (
            <div className="text-mini text-amber-300">No daily comparison available{state.drift.summary ? `: ${state.drift.summary}` : "."}</div>
          )}
        </Card>
        <Card title="Notification delivery">
          {Object.keys(state.delivery.channels).length === 0 ? (
            <div className="text-mini text-slate-500">No delivery channels recorded.</div>
          ) : (
            <table className="w-full text-mini" aria-label="Delivery health">
              <thead>
                <tr className="text-slate-500 border-b border-slate-800">
                  <th className="text-left py-1 px-1 font-normal">Channel</th>
                  <th className="text-left py-1 px-1 font-normal">Messages by status</th>
                  <th className="text-left py-1 px-1 font-normal">Last delivered</th>
                  <th className="text-left py-1 px-1 font-normal">Last failure</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(state.delivery.channels).map(([name, ch]) => (
                  <tr key={name} className="border-b border-slate-800/50 text-slate-300">
                    <td className="py-1 px-1">{name}</td>
                    <td className="py-1 px-1">
                      {DELIVERY_COUNT_FIELDS.filter((status) => typeof ch[status] === "number").map((status) => {
                        const count = ch[status]!;
                        return (
                          <span key={status} className={`mr-2 whitespace-nowrap ${status === "dead" && count ? "text-red-400 font-semibold" : (status === "retry" || status === "deferred") && count ? "text-amber-300" : ""}`}>
                            {status} {count}
                          </span>
                        );
                      })}
                    </td>
                    <td className="py-1 px-1">{fmtTime(ch.last_success)}</td>
                    <td className={`py-1 px-1 ${ch.last_failure ? "text-red-300" : ""}`}>{fmtTime(ch.last_failure)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          <div className="mt-1 text-micro text-slate-500">{state.delivery.basis}</div>
        </Card>
      </div>
        </div>
      </details>
    </div>
  );
}

interface Props {
  deploymentId: string;
  /** null: latest recorded observations; else a saved daily digest day (YYYY-MM-DD). */
  date: string | null;
  onDateChange: (date: string | null) => void;
  pollIntervalMs?: number;
}

export default function AccountStatePanel({ deploymentId, date, onDateChange, pollIntervalMs = 30_000 }: Props) {
  const [state, setState] = useState<AccountState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [days, setDays] = useState<string[]>([]);
  const [book, setBook] = useState<BookPnl | null>(null);

  useEffect(() => {
    let active = true;
    api.listAccountStateDays(deploymentId)
      .then((listing) => { if (active) setDays(listing.days); })
      .catch(() => { if (active) setDays([]); });
    return () => { active = false; };
  }, [deploymentId]);

  useEffect(() => {
    let active = true;
    setState(null);
    setError(null);
    setBook(null);
    const load = () => {
      // A dated digest is frozen as sent; only the latest view adds the broker's P&L.
      if (date === null) {
        api.getBookPnl(deploymentId)
          .then((value) => { if (active) setBook(value); })
          .catch((reason: unknown) => {
            if (active) setBook({ available: false, reason: errorText(reason), source: null });
          });
      }
      api.getAccountState(deploymentId, date)
        .then((snapshot) => {
          if (!active) return;
          setState(snapshot);
          setError(null);
        })
        .catch((reason: unknown) => {
          if (active) setError(errorText(reason));
        });
    };
    load();
    // A dated digest snapshot is frozen: fetch it once. Latest follows the poll.
    const timer = date === null ? setInterval(load, pollIntervalMs) : undefined;
    return () => {
      active = false;
      if (timer) clearInterval(timer);
    };
  }, [deploymentId, date, pollIntervalMs]);

  const options = date !== null && !days.includes(date) ? [date, ...days] : days;
  // Never show a different account or day than the one asked for.
  const wrong = state && (
    state.identity.deployment_id !== deploymentId
      ? `the snapshot is for deployment ${state.identity.deployment_id}, not ${deploymentId}`
      : date !== null && (state.view !== "daily" || state.time.reporting_day !== date)
        ? `asked for the ${date} digest, got ${state.view} snapshot ${state.time.reporting_day ?? ""}`
        : date === null && state.view === "daily"
          ? "asked for the latest observations, got a daily digest snapshot"
          : null
  );

  let body: ReactNode;
  if (wrong) {
    body = <div className="rounded border border-red-500/30 bg-red-500/10 p-2 text-mini text-red-200">Snapshot not shown: {wrong}.</div>;
  } else if (state) {
    body = <SnapshotView state={state} book={date === null ? book : null} />;
  } else if (!error) {
    body = <div className="text-mini text-slate-500">Loading account state...</div>;
  }

  return (
    <section className="space-y-3" aria-label="Account state">
      <div className="flex flex-wrap items-center gap-2">
        <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Account</h3>
        <label className="flex items-center gap-1 text-mini text-slate-400">
          <span>Show</span>
          <select
            aria-label="Account state snapshot"
            value={date ?? ""}
            onChange={(event) => onDateChange(event.target.value || null)}
            className="rounded border border-slate-700 bg-slate-900 px-1 py-0.5 text-mini text-slate-200"
          >
            <option value="">Latest</option>
            {options.map((day) => <option key={day} value={day}>Report of {day}</option>)}
          </select>
        </label>
        {state && !wrong && (
          state.view === "daily" ? (
            <span className="rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-px text-micro font-semibold text-sky-200">
              The report of {state.time.reporting_day}, as it was sent at {fmtTime(state.time.generated_at)}
            </span>
          ) : (
            <span title="The stored records; opening this page does not ask the broker." className="rounded border border-slate-700 bg-slate-800 px-1.5 py-px text-micro text-slate-300">
              As last stored, {fmtTime(state.time.generated_at)}
            </span>
          )
        )}
      </div>
      {state && state.schema_version !== ACCOUNT_STATE_SCHEMA_VERSION && (
        <div className="rounded border border-amber-500/30 bg-amber-500/10 p-2 text-mini text-amber-100">
          This view was built for account-state schema {ACCOUNT_STATE_SCHEMA_VERSION}; the daemon sent {state.schema_version}. Fields it does not know are not shown.
        </div>
      )}
      {error && (
        <div className="rounded border border-red-500/30 bg-red-500/10 p-2 text-mini text-red-200">
          {date !== null ? `Daily digest snapshot for ${date} unavailable` : "Account state unavailable"}: {error}
          {state && date === null && <span className="text-red-300/80"> · showing the snapshot generated {fmtTime(state.time.generated_at)}</span>}
        </div>
      )}
      {body}
    </section>
  );
}
