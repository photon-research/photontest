import { useEffect, useRef } from "react";
import {
  createChart,
  CandlestickSeries,
  HistogramSeries,
  createSeriesMarkers,
  type IChartApi,
  type ISeriesApi,
  type ISeriesMarkersPluginApi,
  type SeriesMarker,
  type Time,
} from "lightweight-charts";
import type { OhlcBar, TradeRecord } from "@/types/run";
import { useThemeStore } from "@/stores/themeStore";
import { tokensFor as semanticTokensFor, type Theme } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";
import { money } from "@/utils/metricFormat";
import type { ChartTable } from "@/utils/chartData";
import { downloadBlob } from "@/utils/download";

interface Props {
  bars: OhlcBar[];
  trade: TradeRecord | null;
  /**
   * The run's full ordered bar/date axis (equity_series.dates). Real trades carry
   * integer bar indices in entry_date/exit_date; this axis maps those indices back
   * to 'YYYY-MM-DD' strings so markers land on the candle axis.
   */
  equityDates?: string[];
  /** Optional theme override; defaults to the global theme store. */
  theme?: Theme;
}

interface ThemeTokens {
  background: string;
  textColor: string;
  gridColor: string;
  upColor: string;
  downColor: string;
  entryColor: string;
  exitColor: string;
}

/**
 * Adapt the shared semantic tokens to lightweight-charts' field names. This keeps
 * a single source of truth (`@/constants/tokens`) while preserving the local shape
 * the chart-construction code below expects.
 */
function tokensFor(theme: Theme): ThemeTokens {
  const t = semanticTokensFor(theme);
  return {
    background: t.chartBg,
    textColor: t.textMuted,
    gridColor: t.grid,
    upColor: t.candleUp,
    downColor: t.candleDown,
    entryColor: t.entry,
    exitColor: t.exit,
  };
}

/** Normalize a date-ish string to 'YYYY-MM-DD' (the bars' time format). */
function normalizeDateStr(s: string): string {
  // Already in 'YYYY-MM-DD' (possibly with a time suffix) → take the date part.
  if (/^\d{4}-\d{2}-\d{2}/.test(s)) return s.slice(0, 10);
  const d = new Date(s);
  if (Number.isNaN(d.getTime())) return s;
  return d.toISOString().slice(0, 10);
}

/**
 * Resolve a trade's entry/exit date field to a 'YYYY-MM-DD' string that lands on
 * the candle axis. Real runs send integer bar indices in `dateField`; we map them
 * back via `idx` into the run's date axis (`equityDates`). Falls back gracefully:
 *
 *  1. dateField is a string matching a bar `time` → use it as-is.
 *  2. idx is a valid index into equityDates → use equityDates[idx] (normalized).
 *  3. dateField is a usable date string → normalize and use it.
 *  4. otherwise → null (caller skips the marker rather than emit a bogus one).
 */
export function resolveTradeTime(
  dateField: string | number | undefined,
  idx: number | undefined,
  equityDates: string[] | undefined,
  bars: OhlcBar[],
): string | null {
  // 1. Exact string match against a known bar time.
  if (typeof dateField === "string" && dateField) {
    if (bars.some((b) => b.time === dateField)) return dateField;
  }
  // 2. Index into the run's date axis.
  if (
    typeof idx === "number" &&
    Number.isInteger(idx) &&
    equityDates &&
    idx >= 0 &&
    idx < equityDates.length
  ) {
    return normalizeDateStr(equityDates[idx]);
  }
  // 2b. dateField itself is an integer index (real runs put the index here too).
  if (typeof dateField === "number" && Number.isInteger(dateField)) {
    if (equityDates && dateField >= 0 && dateField < equityDates.length) {
      return normalizeDateStr(equityDates[dateField]);
    }
    return null; // a bare number with no axis is a UNIX-timestamp trap → skip.
  }
  // 3. dateField is a usable (non-matching) date string → normalize it.
  if (typeof dateField === "string" && dateField) {
    const d = new Date(dateField);
    if (!Number.isNaN(d.getTime())) return normalizeDateStr(dateField);
  }
  // 4. Nothing usable.
  return null;
}

/**
 * Build entry/exit markers for a trade.
 * Entry: arrowUp BELOW the bar at entry_date. Exit: arrowDown ABOVE the bar at
 * exit_date. (lightweight-charts v5 SeriesMarker shape.)
 * Marker times are resolved via resolveTradeTime so integer bar-index trades land
 * on the candle axis; markers that can't be resolved are skipped.
 */
export function buildTradeMarkers(
  trade: TradeRecord,
  tokens: ThemeTokens,
  equityDates: string[] | undefined,
  bars: OhlcBar[],
): SeriesMarker<Time>[] {
  const markers: SeriesMarker<Time>[] = [];
  const entryTime = resolveTradeTime(
    trade.entry_date,
    trade.entry_date_idx,
    equityDates,
    bars,
  );
  const exitTime = resolveTradeTime(
    trade.exit_date,
    trade.exit_date_idx,
    equityDates,
    bars,
  );
  if (entryTime) {
    markers.push({
      time: entryTime as Time,
      position: "belowBar",
      shape: "arrowUp",
      color: tokens.entryColor,
      text: `Entry ${trade.entry_price?.toFixed?.(2) ?? trade.entry_price}`,
    });
  }
  if (exitTime) {
    markers.push({
      time: exitTime as Time,
      position: "aboveBar",
      shape: "arrowDown",
      color: tokens.exitColor,
      text: `Exit ${trade.exit_price?.toFixed?.(2) ?? trade.exit_price}`,
    });
  }
  // markers must be sorted ascending by time for lightweight-charts
  markers.sort((a, b) => String(a.time).localeCompare(String(b.time)));
  return markers;
}

/**
 * CSV export: the bars shown plus the trade markers (a "marker" column on the
 * bar at the marker's time; a marker off the bar axis gets its own row).
 */
export function tradeChartTable(bars: OhlcBar[], markers: SeriesMarker<Time>[]): ChartTable {
  const byTime = new Map<string, string[]>();
  for (const m of markers) byTime.set(String(m.time), [...(byTime.get(String(m.time)) ?? []), m.text ?? m.shape]);
  const rows: ChartTable["rows"] = bars.map((b) => {
    const text = byTime.get(b.time);
    byTime.delete(b.time);
    return [b.time, b.open, b.high, b.low, b.close, b.volume, text ? text.join("; ") : null];
  });
  for (const [time, text] of byTime) rows.push([time, null, null, null, null, null, text.join("; ")]);
  return { headers: ["time", "open", "high", "low", "close", "volume", "marker"], rows };
}

const DASH = "—"; // em-dash placeholder for missing per-trade depth values.

/** Format a depth value (or a dash when absent/non-finite). */
function fmtDepth(v: number | null | undefined, fmt: (n: number) => string): string {
  return typeof v === "number" && Number.isFinite(v) ? fmt(v) : DASH;
}

/** True when a trade carries any L3 per-trade depth field worth showing. */
export function hasTradeDepth(trade: TradeRecord | null): boolean {
  if (!trade) return false;
  return [trade.quantity, trade.worst_point, trade.best_point, trade.r_multiple].some(
    (v) => v !== undefined,
  );
}

export default function TradeChart({ bars, trade, equityDates, theme }: Props) {
  const storeTheme = useThemeStore((s) => s.theme);
  const activeTheme = theme ?? storeTheme;
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);
  const seriesRef = useRef<ISeriesApi<"Candlestick"> | null>(null);
  const volumeRef = useRef<ISeriesApi<"Histogram"> | null>(null);
  // One set of markers per chart: each createSeriesMarkers call adds another set.
  const markersRef = useRef<ISeriesMarkersPluginApi<Time> | null>(null);

  // Create / destroy the chart once per mount.
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    const tokens = tokensFor(activeTheme);
    const chart = createChart(container, {
      layout: {
        background: { color: tokens.background },
        textColor: tokens.textColor,
        attributionLogo: false,
      },
      grid: {
        vertLines: { color: tokens.gridColor },
        horzLines: { color: tokens.gridColor },
      },
      autoSize: true,
      timeScale: { timeVisible: false, borderColor: tokens.gridColor },
      rightPriceScale: { borderColor: tokens.gridColor },
    });
    const series = chart.addSeries(CandlestickSeries, {
      upColor: tokens.upColor,
      downColor: tokens.downColor,
      wickUpColor: tokens.upColor,
      wickDownColor: tokens.downColor,
      borderVisible: false,
    });
    // Keep the candles in the top ~80% so the volume histogram has room below.
    series.priceScale().applyOptions({ scaleMargins: { top: 0.08, bottom: 0.26 } });
    // X14: volume histogram on its own overlay price scale, pinned to the bottom.
    const volume = chart.addSeries(HistogramSeries, {
      priceFormat: { type: "volume" },
      priceScaleId: "volume",
      priceLineVisible: false,
      lastValueVisible: false,
    });
    chart.priceScale("volume").applyOptions({
      scaleMargins: { top: 0.8, bottom: 0 },
    });
    chartRef.current = chart;
    seriesRef.current = series;
    volumeRef.current = volume;
    markersRef.current = createSeriesMarkers(series, []);
    return () => {
      chart.remove();
      chartRef.current = null;
      seriesRef.current = null;
      volumeRef.current = null;
      markersRef.current = null;
    };
    // Recreate the chart on theme change so layout colors update cleanly.
  }, [activeTheme]);

  // Push data + markers whenever bars/trade change.
  useEffect(() => {
    const series = seriesRef.current;
    const chart = chartRef.current;
    if (!series || !chart) return;
    const tokens = tokensFor(activeTheme);
    const candles = bars.map((b) => ({
      time: b.time as Time,
      open: b.open,
      high: b.high,
      low: b.low,
      close: b.close,
    }));
    series.setData(candles);
    // X14: per-bar volume, colored up/down by the bar's direction (close>=open).
    // Missing/non-finite volume contributes 0 so the histogram never NaNs.
    const volume = volumeRef.current;
    if (volume) {
      volume.setData(
        bars.map((b) => ({
          time: b.time as Time,
          value: Number.isFinite(b.volume) ? b.volume : 0,
          color: b.close >= b.open ? `${tokens.upColor}80` : `${tokens.downColor}80`,
        })),
      );
    }
    markersRef.current?.setMarkers(trade ? buildTradeMarkers(trade, tokens, equityDates, bars) : []);
    chart.timeScale().fitContent();
  }, [bars, trade, equityDates, activeTheme]);

  const exportPng = (filename: string) => {
    chartRef.current?.takeScreenshot().toBlob((blob) => {
      if (blob) downloadBlob(`${filename}.png`, blob);
    }, "image/png");
  };
  const tableData = () =>
    tradeChartTable(bars, trade ? buildTradeMarkers(trade, tokensFor(activeTheme), equityDates, bars) : []);

  return (
    <ChartPanel filename={trade ? `trade-${trade.symbol}` : "trade-chart"} className="w-full h-full min-h-[240px]" exportPng={exportPng} data={tableData}>
      <div ref={containerRef} data-testid="trade-chart" data-chart-box className="w-full h-full" />
      {/* L3: per-trade depth badge overlaid on the chart (DOM, not canvas) so
          quantity / adverse+favorable excursion / reward-to-risk read alongside
          the price action. Rendered only when the trade carries depth fields. */}
      {hasTradeDepth(trade) && (
        <div
          data-testid="trade-depth-info"
          className="absolute top-1 left-1 z-10 flex flex-wrap items-center gap-x-2 gap-y-0.5 rounded bg-slate-950/80 px-1.5 py-0.5 text-mini font-mono text-slate-300 pointer-events-none"
        >
          <span title="Quantity (shares)">
            <span className="text-slate-500">Qty </span>
            {fmtDepth(trade!.quantity, (n) => String(n))}
          </span>
          {[trade!.worst_point, trade!.best_point, trade!.r_multiple].some(Number.isFinite) && <>
          <span title="The worst point of this trade's profit, in money" className="text-red-400">
            <span className="text-slate-500">Worst </span>
            {fmtDepth(trade!.worst_point, (n) => `${n >= 0 ? "+" : ""}${money(n)}`)}
          </span>
          <span title="The best point of this trade's profit, its exit included, in money" className="text-emerald-400">
            <span className="text-slate-500">Best </span>
            {fmtDepth(trade!.best_point, (n) => `${n >= 0 ? "+" : ""}${money(n)}`)}
          </span>
          <span
            title="The trade's profit over its worst point; no stop distance is involved"
            className={
              typeof trade!.r_multiple === "number" && Number.isFinite(trade!.r_multiple)
                ? trade!.r_multiple >= 0
                  ? "text-emerald-400"
                  : "text-red-400"
                : "text-slate-500"
            }
          >
            <span className="text-slate-500">Profit / worst point </span>
            {fmtDepth(trade!.r_multiple, (n) => `${n.toFixed(2)}x`)}
          </span>
          </>}
        </div>
      )}
    </ChartPanel>
  );
}
