// Trading-session dates for intraday runs. An intraday run carries the engine's
// session id (the session's trading date, e.g. 20250106) for every bar in
// `equity_series.session_labels`; an overnight CME session that opens Sunday
// 17:00 belongs to Monday's trading date. Daily runs carry no labels, so the
// lookup is null and callers keep showing the civil date.

export interface SessionAxis {
  dates?: string[] | null;
  session_labels?: (number | string)[] | null;
}

/** Resolve a bar (by index into the run's date axis, or by its timestamp) to its session date. */
export type SessionDateOf = (value: unknown, index?: number) => string | null;

/** 20250106 or "20250106" -> "2025-01-06"; an already dashed date passes through. */
export function formatSessionLabel(label: number | string): string {
  const s = String(label);
  return /^\d{8}$/.test(s) ? `${s.slice(0, 4)}-${s.slice(4, 6)}-${s.slice(6, 8)}` : s;
}

export function sessionDateLookup(axis: SessionAxis | null | undefined): SessionDateOf | null {
  const dates = axis?.dates;
  const labels = axis?.session_labels;
  if (!dates || !labels || labels.length === 0 || labels.length !== dates.length) return null;
  let byText: Map<string, number> | null = null;
  let byTime: Map<number, number> | null = null;
  const at = (i: number) => (i >= 0 && i < labels.length ? formatSessionLabel(labels[i]) : null);
  return (value, index) => {
    if (typeof index === "number" && Number.isInteger(index)) return at(index);
    if (typeof value === "number") return Number.isInteger(value) ? at(value) : null;
    if (typeof value !== "string" || !value) return null;
    if (!byText) byText = new Map(dates.map((d, i) => [d, i]));
    const exact = byText.get(value);
    if (exact !== undefined) return at(exact);
    // Same instant written differently (e.g. "T" vs space separator).
    if (!byTime) {
      byTime = new Map();
      dates.forEach((d, i) => {
        const t = Date.parse(d);
        if (!Number.isNaN(t)) byTime!.set(t, i);
      });
    }
    const i = byTime.get(Date.parse(value));
    return i === undefined ? null : at(i);
  };
}

/** A bar timestamp without seconds, e.g. "2025-01-05 17:00". */
export function barTimeText(stamp: string): string {
  return stamp.replace("T", " ").replace(/\.\d+/, "").replace(/(\d{2}:\d{2}):00(?=$|[+\-Z])/, "$1");
}
