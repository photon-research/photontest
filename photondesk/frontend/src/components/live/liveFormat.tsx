// Shared display helpers for the live operator screens.

import { ApiError } from "@/api/client";
import { money, pctFromFraction } from "@/utils/metricFormat";

export const DASH = "—";

export const fmtMoney = (v: number | null | undefined): string =>
  v === null || v === undefined || !Number.isFinite(v) ? DASH : money(v);

export const fmtPct = (v: number | null | undefined): string =>
  v === null || v === undefined || !Number.isFinite(v) ? DASH : pctFromFraction(v);

export const fmtNum = (v: number | null | undefined, digits = 4): string =>
  v === null || v === undefined || !Number.isFinite(v) ? DASH : String(Number(v.toFixed(digits)));

/** "2026-10-06 09:00 UTC" from an ISO timestamp. */
export const fmtTime = (iso: string | null | undefined): string => {
  if (!iso) return DASH;
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return `${d.toISOString().slice(0, 16).replace("T", " ")} UTC`;
};

/** Text colour per fault level (and deployment state). */
export const LEVEL_CLASS: Record<string, string> = {
  ok: "text-green-400",
  info: "text-sky-300",
  warning: "text-amber-300",
  degraded: "text-orange-400",
  critical: "text-red-400",
  halt: "text-red-400",
};

export const LEVEL_BADGE: Record<string, string> = {
  ok: "bg-green-500/15 text-green-300 border-green-500/30",
  info: "bg-sky-500/15 text-sky-200 border-sky-500/30",
  warning: "bg-amber-500/15 text-amber-200 border-amber-500/30",
  degraded: "bg-orange-500/15 text-orange-200 border-orange-500/30",
  critical: "bg-red-500/20 text-red-200 border-red-500/40",
  halt: "bg-red-500/20 text-red-200 border-red-500/40",
};

export function LevelBadge({ level }: { level: string | null | undefined }) {
  const key = level ?? "ok";
  return (
    <span className={`inline-block rounded border px-1.5 py-px text-micro font-semibold uppercase ${LEVEL_BADGE[key] ?? LEVEL_BADGE.info}`}>
      {key}
    </span>
  );
}

/** The fault code of a status reason such as "symbol_data_stale:SOLUSDT". */
export const faultCode = (reason: string): string => reason.split(":", 1)[0];

/** The live server is there and did not answer in time, as while it starts a book: a state, not an error. */
export const isBusy = (error: unknown): boolean => error instanceof ApiError && error.status === 504;

/** Readable text of a failed request: the daemon's `detail` when the body has one. */
export function errorText(error: unknown): string {
  if (!(error instanceof Error)) return String(error);
  const match = /^\d{3}: (\{[\s\S]*\})$/.exec(error.message);
  if (match) {
    try {
      const detail = (JSON.parse(match[1]) as { detail?: unknown }).detail;
      if (typeof detail === "string") return detail;
    } catch {
      // not JSON: show the message as it is
    }
  }
  return error.message;
}

/** Signed money with cents and a currency sign: "+1,234.56 USD", "-0.40 USD"; "—" when null. */
export const fmtPnl = (v: number | null | undefined, currency?: string | null): string => {
  if (v === null || v === undefined || !Number.isFinite(v)) return DASH;
  const rounded = Math.round(v * 100) / 100;
  const text = Math.abs(rounded).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const sign = rounded > 0 ? "+" : rounded < 0 ? "-" : "";
  return `${sign}${text}${currency ? ` ${currency}` : ""}`;
};

/** "$61,240" */
export const usd = (v: number | null | undefined): string =>
  v === null || v === undefined || !Number.isFinite(v) ? DASH : `${v < 0 ? "-" : ""}$${money(Math.abs(v))}`;

/** "+$310", "-$154" */
export const usdChange = (v: number): string => `${v > 0 ? "+" : ""}${usd(v)}`;

/** "42 SPY, 30 QQQ" */
export const sharesText = (rows: { symbol: string; shares: number }[]): string => rows.map((row) => `${fmtNum(row.shares)} ${row.symbol}`).join(", ");

/** What a person typed as money, "20,000" too; null when it is no amount. */
export const parseMoney = (text: string): number | null => {
  const clean = text.replace(/[$,\s]/g, "");
  return /^\d+(\.\d{1,2})?$/.test(clean) && Number(clean) > 0 ? Number(clean) : null;
};

/** The look of the Live page's buttons; big enough for a finger. */
export const BUTTON = "min-h-9 rounded-lg border px-3.5 text-snug cursor-pointer disabled:cursor-default disabled:opacity-50";
export const PLAIN = `${BUTTON} border-slate-600 text-slate-200 hover:bg-slate-800`;
export const PRIMARY = `${BUTTON} border-indigo-500 bg-indigo-500 text-white hover:bg-indigo-400`;
export const DANGER = `${BUTTON} border-red-500/60 text-red-300 hover:bg-red-500/10`;
export const FIELD = "min-h-9 rounded-lg border border-slate-600 bg-slate-900 px-2.5 text-reg text-slate-100 focus:border-indigo-400 focus:outline-none";

export const RealMoney = () => (
  <span className="whitespace-nowrap rounded-full bg-red-600 px-2 py-0.5 text-tiny font-semibold text-white">REAL MONEY</span>
);

/** Signed percent of a fraction: "+1.23%"; "—" when null. */
export const fmtPnlPct = (v: number | null | undefined): string => {
  if (v === null || v === undefined || !Number.isFinite(v)) return DASH;
  // Below 0.1% one more decimal, so a small day still shows its sign.
  const digits = Math.abs(v) < 0.001 ? 3 : 2;
  const text = (v * 100).toFixed(digits);
  return `${v > 0 && Number(text) !== 0 ? "+" : ""}${Number(text) === 0 ? (0).toFixed(digits) : text}%`;
};

export const pnlClass = (v: number | null | undefined): string =>
  v === null || v === undefined || !Number.isFinite(v) || Math.round(v * 100) === 0
    ? "text-slate-300" : v > 0 ? "text-green-400" : "text-red-400";

/** "$ (%)" P&L cell; "unavailable" with the reason as its tooltip when there is no value. */
export function PnlCell({ value, pct, currency, reason }: {
  value: number | null | undefined; pct?: number | null; currency?: string | null; reason?: string | null;
}) {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return <span className="italic text-slate-500" title={reason ?? undefined}>unavailable</span>;
  }
  return (
    <span className={`font-mono tabular-nums ${pnlClass(value)}`}>
      {fmtPnl(value, currency)}{pct !== undefined && <span className="ml-1 text-micro">({fmtPnlPct(pct)})</span>}
    </span>
  );
}
