import type { WFWindow, WfoWindow } from "@/types/analysis";

/** Read the `side` of a grouped IS/OOS metric, tolerating an absent metric/block. */
function metricSide(
  metrics: Record<string, { is: number | null; oos: number | null }> | undefined,
  name: string,
  side: "is" | "oos",
): number | null {
  const m = metrics?.[name];
  if (!m) return null;
  const v = m[side];
  return v == null ? null : v;
}

/**
 * Normalize the backend true-WFO window serialization (`WfoWindow`: date ranges + a
 * grouped IS/OOS `metrics` block) into the flat `WFWindow` shape the shared
 * `WFWindowsTable` / `WFEquityChart` render. OOS values feed the OOS columns; the
 * paired IS values populate the §5.1 IS columns; the per-window winner + profitability
 * (status ok AND positive OOS return) carry through. Defensive: a missing metric or
 * absent block degrades to 0 (OOS columns) / null (IS columns), never throwing.
 */
export function wfoWindowsToTable(windows: WfoWindow[] | undefined | null): WFWindow[] {
  if (!windows || windows.length === 0) return [];
  return windows.map((w) => {
    const oosSharpe = metricSide(w.metrics, "Sharpe", "oos");
    const oosMaxDd = metricSide(w.metrics, "MaxDD", "oos");
    const oosTrades = metricSide(w.metrics, "TotalTrades", "oos");
    return {
      window_number: w.window_number,
      is_start: w.is_date_range?.[0] ?? "",
      is_end: w.is_date_range?.[1] ?? "",
      oos_start: w.oos_date_range?.[0] ?? "",
      oos_end: w.oos_date_range?.[1] ?? "",
      oos_return: w.oos_return ?? 0,
      oos_sharpe: oosSharpe ?? 0,
      oos_max_dd: oosMaxDd ?? 0,
      oos_trades: oosTrades ?? 0,
      profitable: w.status === "ok" && (w.oos_return ?? 0) > 0,
      // Paired IS columns (§5.1) + per-window winner (true-WFO only).
      is_return: metricSide(w.metrics, "ROR", "is"),
      oos_annualized_return: metricSide(w.metrics, "ROR", "oos"),
      paired_metrics: true,
      is_sharpe: metricSide(w.metrics, "Sharpe", "is"),
      is_max_dd: metricSide(w.metrics, "MaxDD", "is"),
      best_config: w.best_config,
    };
  });
}
