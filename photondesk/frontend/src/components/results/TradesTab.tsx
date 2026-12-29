import { useState, useEffect, useMemo, useRef, useCallback } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import { LineChart, X, ChevronUp, ChevronDown } from "lucide-react";
import type { OhlcBar, TradeExplanation, TradeRecord } from "@/types/run";
import { downloadCsv } from "@/utils/csv";
import RecordBox from "./RecordBox";
import { fixed, money, moneyCents, price } from "@/utils/metricFormat";
import { useAnnotationStore } from "@/stores/annotationStore";
import { explainTrade, getRunBars } from "@/api/runs";
import TradeAnnotationPopover from "./TradeAnnotationPopover";
import TradeChart, { resolveTradeTime } from "./TradeChart";
import { exitReason, tradeFunding } from "@/utils/tradeFields";
import { tradeInWindow, type ResultWindow } from "@/utils/resultPeriod";
import { isAccountTrade } from "@/utils/tradeCharts";
import { barTimeText, sessionDateLookup, type SessionDateOf } from "@/utils/sessionDate";

type SortKey = "symbol" | "strategy_name" | "side" | "entry_date" | "exit_date" | "entry_price" | "exit_price" | "pnl_pct" | "pnl" | "bars_held" | "quantity" | "commission" | "slippage_cost" | "worst_point" | "best_point" | "r_multiple" | "funding_accrual" | "exit_kind";
type SortDir = "asc" | "desc";
type WinFilter = "all" | "winners" | "losers";

const COLUMNS: { key: SortKey; label: string; align?: "right" }[] = [
  { key: "symbol", label: "Symbol" },
  { key: "strategy_name", label: "Strategy" },
  { key: "side", label: "Side" },
  { key: "entry_date", label: "Entry" },
  { key: "exit_date", label: "Exit" },
  { key: "entry_price", label: "Entry $", align: "right" },
  { key: "exit_price", label: "Exit $", align: "right" },
  { key: "quantity", label: "Qty", align: "right" },
  { key: "pnl_pct", label: "P&L %", align: "right" },
  { key: "pnl", label: "P&L $", align: "right" },
  { key: "commission", label: "Commission", align: "right" },
  { key: "slippage_cost", label: "Slippage", align: "right" },
  { key: "worst_point", label: "Worst point $", align: "right" },
  { key: "best_point", label: "Best point $", align: "right" },
  { key: "r_multiple", label: "Profit / worst point", align: "right" },
  { key: "funding_accrual", label: "Funding", align: "right" },
  { key: "exit_kind", label: "Reason" },
  { key: "bars_held", label: "Bars", align: "right" },
];

const OPTIONAL_COLUMNS: SortKey[] = ["commission", "slippage_cost", "worst_point", "best_point", "r_multiple", "funding_accrual"];

const COSTS = new Set<SortKey>(["commission", "slippage_cost"]);

/** Sort value of a column (a few columns read fields the trade type does not name). */
function sortValue(t: TradeRecord, key: SortKey): unknown {
  if (key === "funding_accrual") return tradeFunding(t);
  if (key === "exit_kind") return exitReason(t);
  return t[key];
}

const DASH = "—"; // em-dash placeholder for missing per-trade depth values.

/** Render a depth value (or a dash if absent/non-finite) via a formatter. */
function fmtDepth(
  v: number | null | undefined,
  fmt: (n: number) => string,
): string {
  return typeof v === "number" && Number.isFinite(v) ? fmt(v) : DASH;
}

/** Share/contract quantity: whole numbers as integers, fractional sizes to 4 dp (B12). */
export function fmtQty(n: number): string {
  if (Number.isInteger(n)) return n.toLocaleString("en-US");
  return n.toLocaleString("en-US", { maximumFractionDigits: 4 });
}

/** Sign colour only when a depth value exists; empty cells stay muted (B12). */
function depthClass(v: number | null | undefined, colour: string): string {
  return typeof v === "number" && Number.isFinite(v) ? colour : "text-slate-500";
}

/** Round-to-integer dollar string with an explicit sign (matches P&L $). */
function fmtSignedDollar(n: number): string {
  return `${n >= 0 ? "+" : ""}${money(n)}`;
}

function timingBasisLabel(value: string | null | undefined): string | null {
  const basis = value?.trim();
  if (!basis) return null;
  const normalized = basis.toLowerCase();
  const knownLabels: Record<string, string> = {
    known_daily_open: "Known Daily open",
    known_daily_close: "Known Daily close",
    modeled_daily_range_first_fine_event: "Modeled Daily range (first fine event)",
  };
  if (knownLabels[normalized]) return knownLabels[normalized];
  if (!normalized.includes("daily") && !normalized.includes("modeled")) return null;
  return basis.replace(/_/g, " ");
}

const DECISION_TEXT: Record<TradeExplanation["decision"], string> = {
  filled: "Filled",
  scheduled_not_filled: "Scheduled, not filled",
  rejected: "Rejected",
  no_signal: "No signal",
  already_held: "Already held",
  not_recorded: "Nothing recorded",
};

function fmtNumber(v: number | null | undefined): string {
  return typeof v === "number" && Number.isFinite(v) ? fmtQty(v) : DASH;
}

/** X-IDEA-01: the engine's own account of one entry decision. */
function TradeExplanationView({ data }: { data: TradeExplanation }) {
  const rows: [string, string][] = [
    ["Decision", DECISION_TEXT[data.decision] + (data.reason ? ` (${data.reason})` : "")],
    ["Signal / entry bar", `${data.signal_date ?? DASH} / ${data.allocation_date ?? DASH}`],
    ["Score", fmtNumber(data.score)],
    ["Rank", data.rank === null ? (data.candidates_ranked ? "Not recorded by this allocator" : DASH) : `${data.rank} of ${data.candidates_ranked}`],
    ["Cutoff score", fmtNumber(data.cutoff_score)],
    ["Final shares", fmtNumber(data.sizing.sizing_final_shares as number | null | undefined)],
    ["Entry stop / limit", `${fmtNumber(data.entry_stop)} / ${fmtNumber(data.entry_limit)}`],
    ["Fill", data.fill ? `${data.fill.outcome} ${fmtNumber(data.fill.filled_shares)} @ ${fmtNumber(data.fill.exec_price)}` : DASH],
    ["Entry rule", data.entry_rule ?? DASH],
    ["Exit rule", data.exit.exit_rule ?? DASH],
    ["Exit stop / target", `${data.exit.exit_stop ?? DASH} / ${data.exit.exit_limit ?? DASH}`],
    ["Exit fill price", fmtNumber(data.exit.exit_price)],
    ["Closed by", data.trade ? exitReason(data.trade) : DASH],
    ["Commission / slippage", data.trade ? `${fmtDepth(data.trade.commission, moneyCents)} / ${fmtDepth(data.trade.slippage_cost, moneyCents)}` : DASH],
  ];
  if (data.setup_skip.expression) rows.push(["SetupSkip", `${data.setup_skip.expression} = ${String(data.setup_skip.setup_skip_final ?? data.setup_skip.setup_skip ?? DASH)}`]);
  const blockers = Object.entries(data.blockers).map(([k, v]) => `${k.replace(/_/g, " ")}: ${Array.isArray(v) ? v.join(", ") : String(v)}`);
  if (blockers.length) rows.push(["Blocked by", blockers.join("; ")]);
  if (data.note) rows.splice(1, 0, ["Note", data.note]);
  return (
    <dl data-testid="trade-explanation" className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 px-3 py-2 border-b border-slate-800 text-mini">
      {rows.filter(([, value]) => value !== DASH && value !== `${DASH} / ${DASH}`).map(([label, value]) => (
        <div key={label} className="contents">
          <dt className="text-slate-500">{label}</dt>
          <dd className="text-slate-300 font-mono break-all">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

interface TradeTimeCellProps {
  date: string | number;
  dateIndex?: number;
  timestamp?: string | null;
  equityDates?: string[];
  timingBasis?: string | null;
  sessionDateOf?: SessionDateOf | null;
}

/** The bar's own timestamp (intraday runs show it under the session date). */
function barStamp(date: string | number, dateIndex: number | undefined, equityDates: string[] | undefined): string | null {
  const i = typeof dateIndex === "number" ? dateIndex : typeof date === "number" ? date : -1;
  if (equityDates && Number.isInteger(i) && i >= 0 && i < equityDates.length) return equityDates[i];
  return typeof date === "string" && date ? date : null;
}

/** Intraday runs: the trading session's date (the engine's session id), else null. */
function tradeSession(
  sessionDateOf: SessionDateOf | null | undefined, date: string | number, dateIndex?: number,
): string | null {
  return sessionDateOf ? sessionDateOf(date, dateIndex) : null;
}

/** "2025-01-06 (bar 2025-01-05 17:00)" on intraday runs; the civil date otherwise. */
function tradeTimeText(
  date: string | number, dateIndex: number | undefined, equityDates: string[] | undefined,
  sessionDateOf: SessionDateOf | null | undefined,
): string {
  const civil = resolveTradeTime(date, dateIndex, equityDates, []) ?? String(date);
  const session = tradeSession(sessionDateOf, date, dateIndex);
  const stamp = barStamp(date, dateIndex, equityDates);
  return session ? `${session}${stamp ? ` (bar ${barTimeText(stamp)})` : ""}` : civil;
}

function TradeTimeCell({ date, dateIndex, timestamp, equityDates, timingBasis, sessionDateOf }: TradeTimeCellProps) {
  const exactTimestamp = typeof timestamp === "string" && timestamp.trim() ? timestamp : null;
  const time = exactTimestamp ?? resolveTradeTime(date, dateIndex, equityDates, []) ?? String(date);
  const basis = timingBasisLabel(timingBasis);
  const session = tradeSession(sessionDateOf, date, dateIndex);
  const stamp = exactTimestamp ?? barStamp(date, dateIndex, equityDates);
  return (
    <div>
      {session ? (
        <>
          <div title="Trading session (the engine's session date)">{session}</div>
          {stamp && (
            <div className="text-micro text-slate-500" title="Bar time">
              {barTimeText(stamp)}
            </div>
          )}
        </>
      ) : (
        <div>{time}</div>
      )}
      {basis && (
        <div
          className="text-micro text-indigo-300"
          title={`Timing basis: ${timingBasis}`}
        >
          {basis}
        </div>
      )}
    </div>
  );
}

interface Props {
  trades: TradeRecord[] | null;
  /** The account's currency, of a run with `Currency` in its Settings. */
  currency?: string | null;
  sessionId: string;
  runId: string;
  /** The run's ordered bar/date axis (equity_series.dates), used to resolve
   *  integer bar-index trades to real 'YYYY-MM-DD' dates. */
  equityDates?: string[];
  /** Intraday runs: the session (trading date) of each bar, aligned with
   *  `equityDates` (equity_series.session_labels). Trade dates then show the
   *  session's trading date; daily runs pass nothing and keep the civil date. */
  sessionLabels?: (number | string)[] | null;
  /** When set (e.g. from a StrategiesTab row click), pre-selects the strategy
   *  filter. The user can still change it via the select afterward. */
  strategyFilter?: string;
  /** When set (e.g. from a single-strategy StrategiesTab per-symbol row click,
   *  X13), pre-fills the symbol filter. The user can still edit it afterward. */
  symbolFilter?: string;
  /** X14: click-to-open from the Overview equity curve. An ORIGINAL index into
   *  `trades`; when it changes, TradesTab clears any filters that would hide that
   *  trade and opens its price chart. */
  openTradeIndex?: number | null;
  /** G3: the results period; only trades that exit inside it are listed. */
  window?: ResultWindow | null;
}

const MIN_PAD_DAYS = 5;
const MAX_PAD_DAYS = 120;

/**
 * X14: size the price-chart context window proportionally to the trade's duration
 * (`bars_held`) instead of a fixed 20-day pad. Bars are ~daily, so each side gets
 * roughly half the trade's length as context (a 2-bar scalp shows tightly, a long
 * trend trade gets room around it), clamped to [MIN_PAD_DAYS, MAX_PAD_DAYS]. Falls
 * back to the minimum for non-finite/degenerate values.
 */
export function proportionalPadDays(barsHeld: number): number {
  if (!Number.isFinite(barsHeld) || barsHeld <= 0) return MIN_PAD_DAYS;
  const pad = Math.round(barsHeld * 0.5);
  return Math.max(MIN_PAD_DAYS, Math.min(MAX_PAD_DAYS, pad));
}

/** Shift an ISO date string by `days` (negative = earlier). Returns "" if unparseable. */
function shiftDate(iso: string, days: number): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return "";
  d.setDate(d.getDate() + days);
  return d.toISOString().slice(0, 10);
}

export default function TradesTab({ trades, sessionId, runId, equityDates, sessionLabels, strategyFilter: strategyFilterProp, symbolFilter: symbolFilterProp, openTradeIndex, window: win, currency }: Props) {
  const [symbolFilter, setSymbolFilter] = useState(symbolFilterProp ?? "");
  const sessionDateOf = useMemo(
    () => sessionDateLookup({ dates: equityDates, session_labels: sessionLabels }),
    [equityDates, sessionLabels],
  );
  const [strategyFilter, setStrategyFilter] = useState(strategyFilterProp ?? "");
  const [winFilter, setWinFilter] = useState<WinFilter>("all");
  const [sortKey, setSortKey] = useState<SortKey>("entry_date");
  const [sortDir, setSortDir] = useState<SortDir>("asc");
  const [activePopover, setActivePopover] = useState<number | null>(null);
  const [annotatedFilter, setAnnotatedFilter] = useState(false);

  // Chart drill-down: index into the CURRENT filtered/sorted order.
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  // X14: an ORIGINAL trade index requested from the equity curve, pending until
  // the filtered list reflects the cleared filters and we can resolve its row.
  const [pendingOpenIndex, setPendingOpenIndex] = useState<number | null>(null);
  // The bars with their trade and its run's dates: until the next trade's bars
  // are in, the chart and its export stay on the trade they belong to.
  const [loaded, setLoaded] = useState<{ trade: TradeRecord; bars: OhlcBar[]; dates?: string[]; note?: string | null } | null>(null);
  const [barsLoading, setBarsLoading] = useState(false);
  const [barsError, setBarsError] = useState<string | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);

  const { annotations, fetchAnnotations } = useAnnotationStore();

  // Drive the strategy filter from the prop when it changes (e.g. a StrategiesTab
  // row click). The user remains free to change it afterward via the select.
  useEffect(() => {
    if (strategyFilterProp !== undefined) {
      setStrategyFilter(strategyFilterProp);
    }
  }, [strategyFilterProp]);

  // X13: drive the symbol filter from the prop (e.g. a per-symbol row click in a
  // single-strategy StrategiesTab). The user remains free to edit it afterward.
  useEffect(() => {
    if (symbolFilterProp !== undefined) {
      setSymbolFilter(symbolFilterProp);
    }
  }, [symbolFilterProp]);

  useEffect(() => {
    if (sessionId && runId) {
      fetchAnnotations(sessionId, runId);
    }
  }, [sessionId, runId, fetchAnnotations]);

  // X14: a click on the Overview equity curve requests opening a specific trade
  // by its ORIGINAL index. Clear any filters that could hide it, then defer the
  // actual selection to the resolution effect below (which runs once `filtered`
  // reflects the cleared filters).
  useEffect(() => {
    if (openTradeIndex === undefined || openTradeIndex === null) return;
    if (!trades || openTradeIndex < 0 || openTradeIndex >= trades.length) return;
    setSymbolFilter("");
    setStrategyFilter("");
    setWinFilter("all");
    setAnnotatedFilter(false);
    setPendingOpenIndex(openTradeIndex);
  }, [openTradeIndex, trades]);

  const strategies = useMemo(() => {
    if (!trades) return [];
    const names = new Set(trades.map((t) => t.strategy_name || "Portfolio"));
    return Array.from(names).sort();
  }, [trades]);

  // Original indices are kept: annotations and click-to-open address trades by them.
  const indexedTrades = useMemo(() => {
    if (!trades) return [];
    return trades.map((trade, i) => ({ trade, originalIndex: i })).filter(({ trade }) => tradeInWindow(trade, win ?? null));
  }, [trades, win]);
  // Columns some runs do not record: shown only when a trade has a value, and a cost only when one was paid.
  const columns = useMemo(() => {
    const empty = OPTIONAL_COLUMNS.filter((key) => !(trades ?? []).some((t) => Number.isFinite(sortValue(t, key)) && (sortValue(t, key) !== 0 || !COSTS.has(key))));
    // Prices stay in the symbol's money, the profit is in the account's.
    const label = (text: string) => (currency ? text.replace(/^(Entry|Exit) \$$/, "$1 price").replace("$", currency) : text);
    return COLUMNS.filter((c) => !empty.includes(c.key)).map((c) => ({ ...c, label: label(c.label) }));
  }, [trades, currency]);
  const has = (key: SortKey) => columns.some((c) => c.key === key);

  const filtered = useMemo(() => {
    let result = indexedTrades;
    if (symbolFilter) {
      // A whole symbol of the run means that symbol: "A" is not "AAPL".
      const q = symbolFilter.toUpperCase();
      const exact = !!trades?.some((t) => t.symbol.toUpperCase() === q);
      // Opened from By symbol: the trades that were counted there.
      const counted = symbolFilter === symbolFilterProp;
      result = result.filter(({ trade }) => {
        const symbol = trade.symbol.toUpperCase();
        return (exact ? symbol === q : symbol.includes(q)) && (!counted || isAccountTrade(trade));
      });
    }
    if (strategyFilter) {
      result = result.filter(({ trade }) => (trade.strategy_name || "Portfolio") === strategyFilter);
    }
    if (winFilter === "winners") result = result.filter(({ trade }) => trade.pnl > 0);
    if (winFilter === "losers") result = result.filter(({ trade }) => trade.pnl < 0);
    if (annotatedFilter) {
      result = result.filter(({ originalIndex }) => annotations.has(originalIndex));
    }

    const sorted = [...result].sort((a, b) => {
      const aRaw = sortValue(a.trade, sortKey);
      const bRaw = sortValue(b.trade, sortKey);
      // Numeric columns (incl. nullable depth fields): compare as numbers, and
      // always push missing/non-finite values to the END regardless of sort dir.
      if (typeof aRaw === "number" || typeof bRaw === "number") {
        const aNum = typeof aRaw === "number" && Number.isFinite(aRaw) ? aRaw : null;
        const bNum = typeof bRaw === "number" && Number.isFinite(bRaw) ? bRaw : null;
        if (aNum === null && bNum === null) return 0;
        if (aNum === null) return 1;
        if (bNum === null) return -1;
        return sortDir === "asc" ? aNum - bNum : bNum - aNum;
      }
      const aStr = String(aRaw ?? "");
      const bStr = String(bRaw ?? "");
      return sortDir === "asc"
        ? aStr.localeCompare(bStr)
        : bStr.localeCompare(aStr);
    });
    return sorted;
  }, [trades, indexedTrades, symbolFilter, symbolFilterProp, strategyFilter, winFilter, annotatedFilter, annotations, sortKey, sortDir]);

  // X14: once the filtered list reflects the cleared filters, resolve the pending
  // ORIGINAL trade index to its position in the current filtered order and select
  // it (opening the chart). If the trade isn't present (shouldn't happen after
  // clearing filters), the request is simply dropped.
  useEffect(() => {
    if (pendingOpenIndex === null) return;
    const pos = filtered.findIndex(({ originalIndex }) => originalIndex === pendingOpenIndex);
    if (pos >= 0) {
      setSelectedIndex(pos);
      setPendingOpenIndex(null);
    }
  }, [pendingOpenIndex, filtered]);

  const handleSort = (key: SortKey) => {
    if (key === sortKey) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("asc");
    }
  };

  const selected =
    selectedIndex !== null && selectedIndex >= 0 && selectedIndex < filtered.length
      ? filtered[selectedIndex].trade
      : null;

  // Fetch bars whenever the selected trade changes (padding the trade window).
  useEffect(() => {
    if (!selected || !sessionId || !runId) {
      setLoaded(null);
      return;
    }
    let cancelled = false;
    // Resolve integer bar-index trades to real dates BEFORE building the padding
    // window. bars aren't loaded yet, so resolution goes through *_idx/equityDates.
    const entryDate =
      resolveTradeTime(selected.entry_date, selected.entry_date_idx, equityDates, []) ?? "";
    const exitDate =
      resolveTradeTime(selected.exit_date, selected.exit_date_idx, equityDates, []) ?? "";
    const pad = proportionalPadDays(selected.bars_held);
    const start = shiftDate(entryDate, -pad) || undefined;
    const end = shiftDate(exitDate, pad) || undefined;
    setBarsLoading(true);
    setBarsError(null);
    getRunBars(sessionId, runId, selected.symbol, start, end)
      .then((res) => {
        if (cancelled) return;
        setLoaded({ trade: selected, bars: res.bars, dates: equityDates, note: res.note });
      })
      .catch((err) => {
        if (cancelled) return;
        setLoaded(null);
        setBarsError(err instanceof Error ? err.message : "Failed to load bars");
      })
      .finally(() => {
        if (!cancelled) setBarsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected, sessionId, runId, equityDates]);

  const [explanation, setExplanation] = useState<TradeExplanation | null>(null);
  const [explainState, setExplainState] = useState<"idle" | "loading" | string>("idle");
  useEffect(() => {
    setExplanation(null);
    setExplainState("idle");
  }, [selected]);
  const explainSelected = () => {
    if (!selected || !sessionId || !runId || !selected.strategy_name) return;
    const entry = resolveTradeTime(selected.entry_date, selected.entry_date_idx, equityDates, []) ?? String(selected.entry_date);
    setExplainState("loading");
    explainTrade(sessionId, runId, {
      strategy: selected.strategy_name, symbol: selected.symbol, date: entry.slice(0, 10),
      trade_index: filtered[selectedIndex!].originalIndex,
    })
      .then((value) => { setExplanation(value); setExplainState("idle"); })
      .catch((e: unknown) => setExplainState(e instanceof Error ? e.message : String(e)));
  };

  const openTrade = useCallback((index: number) => {
    setSelectedIndex(index);
  }, []);

  const closeChart = useCallback(() => {
    setSelectedIndex(null);
  }, []);

  // Keyboard navigation SCOPED to the trades panel (not global). Bound to the
  // panel container; advances selection within the current sorted/filtered order.
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
      if (e.key === "Escape") {
        if (selectedIndex !== null) {
          e.preventDefault();
          closeChart();
        }
        return;
      }
      if (filtered.length === 0) return;
      const isDown = e.key === "ArrowDown" || e.key === "j";
      const isUp = e.key === "ArrowUp" || e.key === "k";
      if (!isDown && !isUp) return;
      e.preventDefault();
      setSelectedIndex((prev) => {
        if (prev === null) return 0;
        const next = isDown ? prev + 1 : prev - 1;
        return Math.max(0, Math.min(filtered.length - 1, next));
      });
    },
    [filtered.length, selectedIndex, closeChart],
  );

  // Row virtualization: render only the visible window of rows to the DOM so a
  // 10k-trade table stays light (a few hundred <tr> at most, not 10k). The
  // scroll container is the table wrapper div (scrollRef).
  const rowVirtualizer = useVirtualizer({
    count: filtered.length,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => 25,
    overscan: 12,
  });
  const virtualRows = rowVirtualizer.getVirtualItems();
  const totalSize = rowVirtualizer.getTotalSize();
  const paddingTop = virtualRows.length > 0 ? virtualRows[0].start : 0;
  const paddingBottom =
    virtualRows.length > 0
      ? totalSize - virtualRows[virtualRows.length - 1].end
      : 0;

  // Keep the selected row scrolled into view as the user arrow-cycles through
  // the full filtered order (the selected row may be outside the rendered window).
  useEffect(() => {
    if (selectedIndex !== null && selectedIndex >= 0 && selectedIndex < filtered.length) {
      rowVirtualizer.scrollToIndex(selectedIndex, { align: "auto" });
    }
    // rowVirtualizer identity is stable across renders for the same scroll element.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedIndex, filtered.length]);

  const handleExportCsv = () => {
    const headers = columns.map((c) => c.key === "pnl_pct" ? "Return (fraction)" : c.label);
    if (sessionDateOf) headers.push("Entry session", "Exit session");
    const rawNumber = (value: number | null | undefined) =>
      typeof value === "number" && Number.isFinite(value) ? String(value) : "";
    const rows = filtered.map(({ trade }) => [
      trade.symbol,
      trade.strategy_name || "Portfolio",
      trade.side,
      resolveTradeTime(trade.entry_date, trade.entry_date_idx, equityDates, []) ?? String(trade.entry_date),
      resolveTradeTime(trade.exit_date, trade.exit_date_idx, equityDates, []) ?? String(trade.exit_date),
      String(trade.entry_price),
      String(trade.exit_price),
      rawNumber(trade.quantity),
      rawNumber(trade.pnl_pct),
      rawNumber(trade.pnl),
      ...(["commission", "slippage_cost", "worst_point", "best_point", "r_multiple"] as const).filter(has).map((key) => rawNumber(trade[key])),
      ...(has("funding_accrual") ? [rawNumber(tradeFunding(trade))] : []),
      exitReason(trade),
      rawNumber(trade.bars_held),
      ...(sessionDateOf
        ? [
            tradeSession(sessionDateOf, trade.entry_date, trade.entry_date_idx) ?? "",
            tradeSession(sessionDateOf, trade.exit_date, trade.exit_date_idx) ?? "",
          ]
        : []),
    ]);
    downloadCsv("trades.csv", headers, rows);
  };

  if (!trades || trades.length === 0) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500">
        No trades
      </div>
    );
  }
  if (indexedTrades.length === 0) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500">
        No trades closed in this period
      </div>
    );
  }

  return (
    <div
      ref={panelRef}
      className="h-full flex flex-col outline-none"
      tabIndex={0}
      role="grid"
      aria-label="Trades"
      onKeyDown={handleKeyDown}
    >
      {/* Filter bar */}
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
        <input
          type="text"
          placeholder="Filter symbol..."
          value={symbolFilter}
          onChange={(e) => setSymbolFilter(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-tiny text-slate-300 w-28 outline-none focus:border-indigo-500"
        />
        <select
          value={strategyFilter}
          onChange={(e) => setStrategyFilter(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-tiny text-slate-300 outline-none focus:border-indigo-500"
        >
          <option value="">All strategies</option>
          {strategies.map((s) => (
            <option key={s} value={s}>{s}</option>
          ))}
        </select>
        <div className="flex items-center gap-1 ml-2">
          {(["all", "winners", "losers"] as const).map((f) => (
            <button
              key={f}
              onClick={() => setWinFilter(f)}
              className={`px-2 py-0.5 text-mini rounded ${
                winFilter === f
                  ? "bg-indigo-600 text-white"
                  : "bg-slate-900 text-slate-400 hover:text-slate-300"
              }`}
            >
              {f.charAt(0).toUpperCase() + f.slice(1)}
            </button>
          ))}
        </div>
        <button
          onClick={() => setAnnotatedFilter((v) => !v)}
          className={`px-2 py-0.5 text-mini rounded ${
            annotatedFilter
              ? "bg-indigo-600 text-white"
              : "bg-slate-900 text-slate-400 hover:text-slate-300"
          }`}
        >
          Annotated
        </button>
        <RecordBox what="track_excursions" />
        <span className="ml-auto text-mini text-slate-500" data-testid="trades-count" title={win && !win.full ? `Trades that closed in ${win.start} → ${win.end}` : undefined}>
          {filtered.length.toLocaleString()} / {indexedTrades.length.toLocaleString()}
        </span>
        <button
          onClick={handleExportCsv}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer ml-2"
          title="Export to CSV"
        >
          CSV
        </button>
      </div>

      {/* Body: table + optional chart side panel */}
      <div className="flex-1 flex min-h-0">
      {/* Table */}
      <div ref={scrollRef} className="flex-1 overflow-auto min-w-0">
        <table className="w-full text-tiny">
          <thead className="sticky top-0 bg-slate-950">
            <tr className="border-b border-slate-800">
              <th className="w-7 px-1 py-1"></th>
              <th className="w-6 px-1 py-1"></th>
              {columns.map((col) => (
                <th
                  key={col.key}
                  onClick={() => handleSort(col.key)}
                  className={`px-2 py-1 font-medium text-slate-500 cursor-pointer hover:text-slate-300 select-none ${
                    col.align === "right" ? "text-right" : "text-left"
                  } ${sortKey === col.key ? "text-indigo-400" : ""}`}
                >
                  <span>{col.label}</span>
                  {sortKey === col.key && (
                    <span className="ml-0.5 inline-flex align-middle" aria-hidden="true">{sortDir === "asc" ? <ChevronUp size={11} /> : <ChevronDown size={11} />}</span>
                  )}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {paddingTop > 0 && (
              <tr aria-hidden="true">
                <td colSpan={2 + columns.length} style={{ height: paddingTop, padding: 0, border: 0 }} />
              </tr>
            )}
            {virtualRows.map((virtualRow) => {
              const rowIndex = virtualRow.index;
              const { trade, originalIndex } = filtered[rowIndex];
              return (
              <tr
                key={`${trade.symbol}-${trade.entry_date}-${originalIndex}`}
                data-index={rowIndex}
                ref={rowVirtualizer.measureElement}
                data-testid={selectedIndex === rowIndex ? "trade-row-selected" : "trade-row"}
                aria-selected={selectedIndex === rowIndex}
                onClick={() => setSelectedIndex(rowIndex)}
                onDoubleClick={() => openTrade(rowIndex)}
                className={`border-b border-slate-900 cursor-pointer ${
                  selectedIndex === rowIndex
                    ? "bg-indigo-900/40"
                    : "hover:bg-slate-900/50"
                }`}
              >
                <td className="px-1 py-1 relative">
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      setActivePopover(activePopover === originalIndex ? null : originalIndex);
                    }}
                    className={`w-3 h-3 rounded-full border cursor-pointer ${
                      annotations.has(originalIndex)
                        ? "bg-indigo-500 border-indigo-400"
                        : "border-slate-700 hover:border-slate-500"
                    }`}
                  />
                  {activePopover === originalIndex && (
                    <TradeAnnotationPopover
                      sessionId={sessionId}
                      runId={runId}
                      tradeIndex={originalIndex}
                      annotation={annotations.get(originalIndex) ?? null}
                      onClose={() => setActivePopover(null)}
                    />
                  )}
                </td>
                <td className="px-1 py-1">
                  <button
                    onClick={(e) => {
                      e.stopPropagation();
                      openTrade(rowIndex);
                    }}
                    title="Open price chart"
                    aria-label="Open price chart"
                    className="text-slate-500 hover:text-indigo-400 cursor-pointer leading-none"
                  >
                    <LineChart size={12} aria-hidden />
                  </button>
                </td>
                <td className="px-2 py-1 text-slate-300 font-mono">{trade.symbol}{trade.simulated && <span className="ml-1 text-warning" title="Entered on a simulated price">simulated</span>}</td>
                <td className="px-2 py-1 text-slate-400">{trade.strategy_name || "Portfolio"}</td>
                <td className="px-2 py-1 text-slate-400">{trade.side}</td>
                <td className="px-2 py-1 text-slate-400 font-mono">
                  <TradeTimeCell
                    date={trade.entry_date}
                    dateIndex={trade.entry_date_idx}
                    timestamp={trade.entry_timestamp}
                    equityDates={equityDates}
                    timingBasis={trade.entry_timing_basis}
                    sessionDateOf={sessionDateOf}
                  />
                </td>
                <td className="px-2 py-1 text-slate-400 font-mono">
                  <TradeTimeCell
                    date={trade.exit_date}
                    dateIndex={trade.exit_date_idx}
                    timestamp={trade.exit_timestamp}
                    equityDates={equityDates}
                    timingBasis={trade.exit_timing_basis}
                    sessionDateOf={sessionDateOf}
                  />
                </td>
                <td className="px-2 py-1 text-slate-400 font-mono text-right">{price(trade.entry_price)}</td>
                <td className="px-2 py-1 text-slate-400 font-mono text-right">{price(trade.exit_price)}</td>
                <td className="px-2 py-1 text-slate-400 font-mono text-right">
                  {fmtDepth(trade.quantity, fmtQty)}
                </td>
                {/* FF5: sign-colored cells use the semantic status classes
                    (`text-positive`/`text-negative`) KpiCards uses — they resolve
                    to themed CSS vars per `[data-theme]`, so this dense surface
                    re-colors in light mode instead of staying locked to the dark
                    emerald/red literals (which also fail WCAG-AA on white). */}
                <td className={`px-2 py-1 font-mono text-right ${trade.pnl_pct >= 0 ? "text-positive" : "text-negative"}`}>
                  {fixed(trade.pnl_pct * 100, 2)}%
                </td>
                <td className={`px-2 py-1 font-mono text-right ${trade.pnl >= 0 ? "text-positive" : "text-negative"}`}>
                  {trade.pnl >= 0 ? "+" : ""}{money(trade.pnl)}
                </td>
                {(["commission", "slippage_cost"] as const).filter(has).map((key) => (
                  <td key={key} className={`px-2 py-1 font-mono text-right ${depthClass(trade[key], "text-slate-400")}`}>{fmtDepth(trade[key], moneyCents)}</td>
                ))}
                {(["worst_point", "best_point"] as const).filter(has).map((key) => (
                  <td key={key} className={`px-2 py-1 font-mono text-right ${depthClass(trade[key], (trade[key] ?? 0) < 0 ? "text-negative" : "text-positive")}`}>{fmtDepth(trade[key], fmtSignedDollar)}</td>
                ))}
                {has("r_multiple") && <td
                  className={`px-2 py-1 font-mono text-right ${
                    typeof trade.r_multiple === "number" && Number.isFinite(trade.r_multiple)
                      ? trade.r_multiple >= 0
                        ? "text-positive"
                        : "text-negative"
                      : "text-slate-500"
                  }`}
                >
                  {fmtDepth(trade.r_multiple, (n) => `${fixed(n, 2)}x`)}
                </td>}
                {has("funding_accrual") && (
                  <td className={`px-2 py-1 font-mono text-right ${depthClass(tradeFunding(trade), (tradeFunding(trade) ?? 0) >= 0 ? "text-positive" : "text-negative")}`}>
                    {fmtDepth(tradeFunding(trade), moneyCents)}
                  </td>
                )}
                <td className="px-2 py-1 text-slate-400" data-reason>{exitReason(trade)}</td>
                <td className="px-2 py-1 text-slate-400 font-mono text-right">{trade.bars_held}</td>
              </tr>
              );
            })}
            {paddingBottom > 0 && (
              <tr aria-hidden="true">
                <td colSpan={2 + columns.length} style={{ height: paddingBottom, padding: 0, border: 0 }} />
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Chart side panel */}
      {selected && (
        <div
          data-testid="trade-chart-panel"
          data-enlarge-root
          className="w-[46%] min-w-[320px] border-l border-slate-800 flex flex-col"
        >
          <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
            <span className="text-tiny text-slate-300 font-mono">{selected.symbol}</span>
            <span className="text-mini text-slate-500">
              {tradeTimeText(selected.entry_date, selected.entry_date_idx, equityDates, sessionDateOf)}
              {" → "}
              {tradeTimeText(selected.exit_date, selected.exit_date_idx, equityDates, sessionDateOf)}
            </span>
            <span
              className={`text-mini font-mono ${
                selected.pnl >= 0 ? "text-emerald-400" : "text-red-400"
              }`}
            >
              {selected.pnl >= 0 ? "+" : ""}
              {money(selected.pnl)}
            </span>
            {sessionId && runId && selected.strategy_name && (
              <button
                onClick={explainSelected}
                disabled={explainState === "loading"}
                title="Rerun this entry date with a trace and explain the decision"
                className="ml-auto text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer disabled:opacity-50"
              >
                {explainState === "loading" ? "Explaining…" : "Why?"}
              </button>
            )}
            <button
              onClick={closeChart}
              title="Close chart (Esc)"
              aria-label="Close chart"
              className={`${sessionId && runId && selected.strategy_name ? "" : "ml-auto "}text-slate-500 hover:text-slate-300 cursor-pointer leading-none`}
            >
              <X size={12} aria-hidden />
            </button>
          </div>
          {explanation && <TradeExplanationView data={explanation} />}
          {explainState !== "idle" && explainState !== "loading" && (
            <div className="px-3 py-1 border-b border-slate-800 text-mini text-red-400">Explain failed: {explainState}</div>
          )}
          {loaded?.note && <div role="note" className="px-3 py-1 border-b border-slate-800 text-mini text-amber-300/90">{loaded.note}</div>}
          <div className="flex-1 min-h-0 relative">
            {barsLoading && (
              // Over the previous trade's chart and its buttons, not behind them.
              <div className="absolute inset-0 z-30 flex items-center justify-center bg-slate-950/70 text-tiny text-slate-500">
                Loading bars…
              </div>
            )}
            {barsError && !barsLoading && (
              <div className="absolute inset-0 flex items-center justify-center text-tiny text-red-400">
                {barsError}
              </div>
            )}
            {!barsLoading && !barsError && !loaded?.bars.length && (
              <div className="absolute inset-0 flex items-center justify-center text-tiny text-slate-500">
                No bars for this symbol/range
              </div>
            )}
            {!!loaded?.bars.length && <TradeChart bars={loaded.bars} trade={loaded.trade} equityDates={loaded.dates} />}
          </div>
        </div>
      )}
      </div>
    </div>
  );
}
