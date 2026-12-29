import { useMemo, useState, useCallback, useEffect } from "react";
import { Plot } from "@/plotly";
import type { EquitySeries, TradeRecord } from "@/types/run";
import { extractRelayoutRange } from "@/utils/normalize";
import { isBenchmark } from "@/utils/benchmarkStats";
import { downsampleXY } from "@/utils/downsample";
import { earned, falls as fallsOf, growth, type Earned } from "@/utils/returns";
import { percentBaseLabel, saysPercentBase } from "@/utils/strategyStats";
import { riskScale, scaled, STRATEGY_LINES, STRATEGY_LINES_LABEL, type StrategyLines } from "@/utils/strategyLines";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor, type Theme } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";
import { Segmented } from "@/components/compare/WorkbenchCharts";
import { wideTable } from "@/utils/chartData";
import { useSettingsStore } from "@/stores/settingsStore";
import { useStrategyColors } from "@/hooks/useStrategyColors";
import {
  ALL_PERIOD,
  day,
  primaryCurveKey,
  resolveWindow,
  type ResultWindow,
} from "@/utils/resultPeriod";

const STRATEGY_PREFIX = /^Strategy:\s*/;

/** A sleeve curve ("Strategy: X") gives its strategy name; other curves give null. */
function sleeveName(curve: string): string | null {
  return STRATEGY_PREFIX.test(curve) ? fileLabel(curve.replace(STRATEGY_PREFIX, "")) : null;
}

/**
 * FF6(b): curve keys can carry a verbose internal suffix (e.g. "Momentum [alloc]")
 * that is noise in the legend. Trim a trailing bracketed tag so the legend shows
 * the clean strategy name. Benchmark detection still keys off the raw curve name,
 * so only the *displayed* label is shortened. A saved file keeps this name.
 */
function fileLabel(name: string): string {
  return name.replace(/\s*\[[^\]]*\]\s*$/, "").trim() || name;
}

/** The name on screen: a strategy by its name alone, and the account. */
const legendLabel = (curve: string) =>
  sleeveName(curve) ?? (curve === "Combined" || curve === "Portfolio" ? "Account" : fileLabel(curve));

/** A run in which no strategy ever held anything shows the account alone, not the share each one got. */
function withoutIdle(series: EquitySeries | null): EquitySeries | null {
  const sleeves = Object.entries(series?.curves ?? {}).filter(([name]) => sleeveName(name) !== null);
  if (!series || sleeves.length === 0 || sleeves.some(([, values]) => values.some((v) => v !== values[0]))) return series;
  return { ...series, curves: Object.fromEntries(Object.entries(series.curves).filter(([name]) => sleeveName(name) === null)) };
}

/** The curve names sit above the chart; a saved picture carries them itself. */
const IMAGE_LAYOUT = { showlegend: true, legend: { x: 0.01, y: 0.99, borderwidth: 1, font: { size: 11 } } };

/** A fall from a peak to its recovery (or the period's end), as dates of the axis. */
export interface ChartFall {
  number: number;
  start: string;
  end: string;
}

/** Plotly gives "2020-01-06 10:30" for a bar stored as "2020-01-06T10:30:00". */
const minute = (date: string) => date.replace("T", " ").slice(0, 16).padEnd(16, " 00:00");

// Drag on either chart picks a date range (x only); spikes mark the shared cursor.
const X_AXIS = {
  gridwidth: 1, showgrid: true, zeroline: false, type: "date" as const,
  showspikes: true, spikemode: "across" as const, spikesnap: "cursor" as const, spikethickness: 1, spikedash: "dot" as const,
};

function equityLayoutFor(theme: Theme, log: boolean, rebased: string | null, flat: boolean, lines: StrategyLines) {
  const title = [
    ...(rebased ? [`Growth of 100 from ${rebased}`] : []),
    // A saved picture has to say it too.
    ...(lines === "risk" ? ["Strategies at the same risk"] : []),
  ].join("<br>");
  return buildChartLayout(theme, {
    margin: { l: 55, r: 20, t: 15, b: 35 },
    xaxis: X_AXIS,
    yaxis: {
      gridwidth: 1, showgrid: true, zeroline: false, fixedrange: true, type: log ? ("log" as const) : ("linear" as const),
      // A line that never moves has no range of its own: the axis would show thousandths.
      ...(flat ? { rangemode: "tozero" as const } : {}),
      ...(title ? { title: { text: title, font: { size: 10 } } } : {}),
    },
    dragmode: "zoom" as const,
    hovermode: "x" as const,
    showlegend: false,
  });
}

function drawdownLayoutFor(theme: Theme) {
  return buildChartLayout(theme, {
    margin: { l: 55, r: 20, t: 5, b: 25 },
    xaxis: X_AXIS,
    yaxis: { gridwidth: 1, showgrid: true, zeroline: false, fixedrange: true, title: { text: "Drawdown %", font: { size: 10 } } },
    dragmode: "zoom" as const,
    hovermode: "x" as const,
    showlegend: false,
  });
}

interface ClickedPoint {
  x?: unknown;
  y?: unknown;
  customdata?: unknown;
  xaxis?: { d2p?: (value: unknown) => number };
  yaxis?: { d2p?: (value: unknown) => number };
}

/** Whether the mouse was on this marker (they are 8 pixels high), not just near its date. */
function onMarker(point: ClickedPoint, mouse: MouseEvent | undefined): boolean {
  const area = (mouse?.target as Element | null | undefined)?.getBoundingClientRect?.();
  const x = point.xaxis?.d2p?.(point.x);
  const y = point.yaxis?.d2p?.(point.y);
  return mouse !== undefined && area !== undefined && x !== undefined && y !== undefined
    && Math.abs(mouse.clientX - area.left - x) <= 8 && Math.abs(mouse.clientY - area.top - y) <= 8;
}

// Stable props: react-plotly redraws when data, layout or config change identity,
// and the hover readout re-renders this component on every move.
const PLOT_CONFIG = { responsive: true, displayModeBar: false, doubleClick: "reset" as const };

const money = (v: number) => v.toLocaleString(undefined, { maximumFractionDigits: 0 });
const signedPct = (v: number) => `${v >= 0 ? "+" : ""}${v.toFixed(2)}%`;

interface OtherLine { name: string; dates: string[]; values: number[]; earned: Earned }

interface Props {
  /** The portfolio of the run, whose strategies keep their colours. */
  script: string;
  equitySeries: EquitySeries | null;
  trades?: TradeRecord[];
  showTrades?: boolean;
  /** Render the internal drawdown panel. Defaults to true. */
  showDrawdown?: boolean;
  /** X14: click-to-open — invoked with the clicked marker's index into `trades`
   *  so the parent can open that trade (e.g. switch to the Trades tab + select). */
  onSelectTrade?: (tradeIndex: number) => void;
  /** The first day nobody had seen when the script was frozen: a line stands there. */
  unseenFrom?: string;
  /** The last day on which a symbol of the run is simulated history: both charts are shaded up to there. */
  simulatedUntil?: string;
  /** G2: the pinned baseline run's account curve, drawn dashed behind this run. */
  baseline?: OtherLine | null;
  /** The account after tax, of a script with TaxRates. */
  afterTax?: OtherLine | null;
  /** G3: the results period. Only its bars are drawn; a part of the run is
   *  rebased to 100 at its opening value. Defaults to the whole run. */
  window?: ResultWindow | null;
  /** G3: a drag picks a date range, a double-click (null) goes back to the whole run. */
  onRangeChange?: (range: [string, string] | null) => void;
  /** The falls to shade and number on both charts. */
  falls?: ChartFall[];
  /** A click inside a shaded fall, by its number. */
  onPickFall?: (number: number) => void;
}

export default function EquityCurve({
  script, equitySeries: series, trades, showTrades, showDrawdown = true, onSelectTrade, baseline, afterTax, window: windowProp, onRangeChange, falls, onPickFall, unseenFrom, simulatedUntil,
}: Props) {
  const equitySeries = useMemo(() => withoutIdle(series), [series]);
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const [log, setLog] = useState(false);
  // The hovered bar (index into the window) and the chart under the mouse.
  const [hoverState, setHover] = useState<{ idx: number; source: "equity" | "dd"; dates: string[] } | null>(null);
  // Curves switched off in the legend row, by curve name.
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());

  const win = useMemo(
    () => windowProp ?? resolveWindow(ALL_PERIOD, equitySeries),
    [windowProp, equitySeries],
  );
  const primaryKey = equitySeries ? primaryCurveKey(equitySeries.curves) : null;
  // A part of the run is drawn as growth of 100 from its opening value.
  const rebase = !!win && !win.full;
  const winDates = useMemo(
    () => (equitySeries && win ? equitySeries.dates.slice(win.i0, win.i1 + 1) : []),
    [equitySeries, win],
  );

  const sleeveNames = useMemo(
    () => Object.keys(equitySeries?.curves ?? {}).map(sleeveName).filter((n): n is string => n !== null),
    [equitySeries],
  );
  const sleeveColor = useStrategyColors(script, sleeveNames);
  const savedLines = useSettingsStore((s) => s.strategyLines);
  const setLines = useSettingsStore((s) => s.setStrategyLines);
  // The choice is there when strategies can be compared with each other and with the account.
  const canScale = sleeveNames.length > 1 && primaryKey !== null && sleeveName(primaryKey) === null;
  const lines: StrategyLines = canScale ? savedLines : "money";
  const curveColor = useCallback(
    (curve: string) => {
      const sleeve = sleeveName(curve);
      return sleeve ? sleeveColor(sleeve) : tokens.text;
    },
    [sleeveColor, tokens],
  );

  /** What each strategy's returns are multiplied by, by curve name; empty unless every one is drawn at the same risk. */
  const scales = useMemo(() => {
    if (lines !== "risk" || !equitySeries || !win || primaryKey === null) return new Map<string, number>();
    const account = earned(equitySeries, primaryKey);
    return new Map(Object.keys(equitySeries.curves).filter((name) => sleeveName(name) !== null)
      .map((name) => [name, riskScale(earned(equitySeries, name), account, win.i0, win.i1)]));
  }, [lines, equitySeries, win, primaryKey]);
  /** The name on screen, with the scale of a strategy whose returns are scaled. */
  const label = useCallback((name: string) => {
    const by = scales.get(name);
    return by === undefined ? legendLabel(name) : `${legendLabel(name)} ×${by.toFixed(1)}`;
  }, [scales]);

  /** The account's growth of 100 inside the window. */
  const own = useMemo(
    () => (equitySeries && win && primaryKey !== null ? growth(earned(equitySeries, primaryKey), win.i0, win.i1) : []),
    [equitySeries, win, primaryKey],
  );
  /** Every curve's values inside the window (rebased for a part of the run). */
  const shown = useMemo(() => {
    if (!equitySeries || !win || primaryKey === null) return [] as { name: string; values: (number | null)[] }[];
    return Object.entries(equitySeries.curves).map(([name, money]: [string, (number | null)[]]) => {
      const by = scales.get(name);
      if (by !== undefined) {
        // Every strategy starts at the account's own first value.
        const from = rebase ? 100 : equitySeries.curves[primaryKey][win.i0] ?? 100;
        const line = scaled(earned(equitySeries, name), by);
        return { name, values: growth(line, win.i0, win.i1).map((v) => (v === null ? null : (v * from) / 100)) };
      }
      if (!rebase) return { name, values: money.slice(win.i0, win.i1 + 1) };
      const line = earned(equitySeries, name);
      const first = money.findIndex((v, i) => i >= win.i0 && i <= win.i1 && v !== null);
      if (first < 0 || money[Math.max(win.i0 - 1, 0)] !== null) return { name, values: growth(line, win.i0, win.i1) };
      // No value before the period: the line starts level with the run's own, or
      // at 100 when it is bought inside the period.
      const bought = money.findIndex((v) => v !== null) === first && money[first] !== equitySeries.curves[primaryKey][first];
      const level = bought ? 100 : own[first - win.i0] ?? 100;
      return { name, values: [...Array<null>(first - win.i0).fill(null), ...growth(line, first, win.i1, level)] };
    });
  }, [equitySeries, win, primaryKey, rebase, own, scales]);

  const equityTraces = useMemo(
    () => shown.map(({ name, values }) => {
      const { x, y } = downsampleXY(winDates, values);
      return {
        x,
        y,
        type: "scatter" as const,
        mode: "lines" as const,
        name: label(name),
        visible: !hidden.has(name),
        line: isBenchmark(name)
          ? { width: 1.5, dash: "dash" as const, color: tokens.benchmark }
          : { width: name === primaryKey && canScale ? 2.5 : 1.5, color: curveColor(name) },
        // The account stands out from its strategies: thicker, and above them.
        ...(name === primaryKey && canScale ? { zorder: 1 } : {}),
      };
    }),
    [shown, winDates, tokens, curveColor, hidden, label, primaryKey, canScale],
  );

  const otherTraces = useMemo(() => {
    // Amber like the Baseline badge, so it is not mistaken for the grey benchmark.
    const lines = [[baseline, tokens.exit, "dash"], [afterTax, tokens.text, "dot"]] as const;
    return lines.flatMap(([other, color, dash]) => {
      if (!other || !win) return [];
      // The line's own bars inside the window's dates, rebased like this run.
      const keep = other.dates.map((d, i) => [d, i] as const).filter(([d]) => day(d) >= win.start && day(d) <= win.end);
      if (keep.length === 0) return [];
      const values = rebase ? growth(other.earned, keep[0][1], keep[keep.length - 1][1]) : keep.map(([, i]) => other.values[i]);
      const { x, y } = downsampleXY(keep.map(([d]) => d), values);
      return [{
        x,
        y,
        type: "scatter" as const,
        mode: "lines" as const,
        name: other.name,
        visible: !hidden.has(other.name),
        line: { width: 1.5, dash, color },
      }];
    });
  }, [baseline, afterTax, win, rebase, tokens, hidden]);

  const drawdowns = useMemo(() => {
    if (!equitySeries || !win) return [] as { name: string; dd: (number | null)[] }[];
    return Object.keys(equitySeries.curves).map((name) => {
      const line = scaled(earned(equitySeries, name), scales.get(name) ?? 1);
      return { name, dd: fallsOf(growth(line, win.i0, win.i1), line.added) };
    });
  }, [equitySeries, win, scales]);

  const drawdownTraces = useMemo(() => {
    const own = drawdowns.filter(({ name }) => !isBenchmark(name));
    return drawdowns.map(({ name, dd }) => {
      const { x, y } = downsampleXY(winDates, dd);
      // A lone curve is the loss series (red); with sleeves,
      // each curve keeps its equity colour and only the portfolio is filled.
      const color = own.length === 1 ? tokens.negative : curveColor(name);
      const filled = !isBenchmark(name) && (own.length === 1 || sleeveName(name) === null);
      return {
        x,
        y,
        type: "scatter" as const,
        mode: "lines" as const,
        name: label(name),
        visible: !hidden.has(name),
        fill: filled ? ("tozeroy" as const) : undefined,
        fillcolor: filled ? `${color}26` : undefined,
        line: isBenchmark(name)
          ? { width: 1, dash: "dash" as const, color: tokens.benchmark }
          : { color, width: 1 },
      };
    });
  }, [drawdowns, winDates, tokens, curveColor, hidden, label]);

  const legend = useMemo(
    () => [
      ...shown.map(({ name }) => ({
        name, label: label(name), dashed: isBenchmark(name), color: isBenchmark(name) ? tokens.benchmark : curveColor(name),
      })),
      ...otherTraces.map(({ name, line }) => ({ name, label: name, dashed: true, color: line.color })),
    ],
    [shown, otherTraces, tokens, curveColor, label],
  );
  const toggleCurve = (name: string) =>
    setHidden((current) => {
      const next = new Set(current);
      if (!next.delete(name)) next.add(name);
      return next;
    });

  const equityLayout = useMemo(
    () => equityLayoutFor(theme, log, rebase && win ? win.start : null, shown.every(({ values }) => values.every((v) => v === shown[0].values[0])), lines),
    [theme, log, rebase, win, shown, lines],
  );
  const ddLayout = useMemo(() => drawdownLayoutFor(theme), [theme]);

  const tradeTraces = useMemo(() => {
    if (!showTrades || !trades || !trades.length || !equitySeries || !win || primaryKey === null || hidden.has(primaryKey)) return [];
    const dates = equitySeries.dates;
    const values = shown.find((c) => c.name === primaryKey)?.values ?? [];

    const findNearest = (dateStr: string) => {
      let best = 0;
      for (let i = 0; i < dates.length; i++) {
        if (dates[i] <= dateStr) best = i;
      }
      return best;
    };
    // Real runs send integer bar indices into this date axis (as TradeChart reads
    // them); only date strings go through the nearest-date lookup.
    const barIndex = (field: string | number, idx: number | undefined): number | null => {
      const i = typeof idx === "number" ? idx : typeof field === "number" ? field : null;
      if (i === null) return findNearest(String(field));
      return Number.isInteger(i) && i >= 0 && i < dates.length ? i : null;
    };
    const inside = (i: number) => i >= win.i0 && i <= win.i1;

    const entryX: string[] = [];
    const entryY: (number | null)[] = [];
    const entryText: string[] = [];
    const entryIndex: number[] = [];
    const exitX: string[] = [];
    const exitY: (number | null)[] = [];
    const exitText: string[] = [];
    // X14: per-point original trade index (customdata) so a marker click maps back
    // to the trade; per-point exit color so winners/losers are visually distinct.
    const exitIndex: number[] = [];
    const exitColors: string[] = [];

    trades.forEach((t, i) => {
      const ei = barIndex(t.entry_date, t.entry_date_idx);
      const xi = barIndex(t.exit_date, t.exit_date_idx);
      if (ei === null || xi === null) return;
      if (inside(ei)) {
        entryX.push(dates[ei]);
        entryY.push(values[ei - win.i0]);
        entryText.push(`${t.symbol} ${t.side} entry @ ${t.entry_price.toFixed(2)}`);
        entryIndex.push(i);
      }
      if (inside(xi)) {
        exitX.push(dates[xi]);
        exitY.push(values[xi - win.i0]);
        exitText.push(`${t.symbol} ${t.pnl >= 0 ? "+" : ""}${money(t.pnl)} (${(t.pnl_pct * 100).toFixed(1)}%)`);
        exitIndex.push(i);
        exitColors.push(t.pnl >= 0 ? tokens.positive : tokens.negative);
      }
    });

    return [
      {
        x: entryX, y: entryY, text: entryText, customdata: entryIndex,
        type: "scatter" as const, mode: "markers" as const, name: "Entries",
        marker: { symbol: "triangle-up", size: 8, color: tokens.positive },
        hovertemplate: "%{text}<extra></extra>",
      },
      {
        x: exitX, y: exitY, text: exitText, customdata: exitIndex,
        type: "scatter" as const, mode: "markers" as const, name: "Exits",
        marker: { symbol: "triangle-down", size: 8, color: exitColors },
        hovertemplate: "%{text}<extra></extra>",
      },
    ];
  }, [showTrades, trades, equitySeries, win, shown, primaryKey, tokens, hidden]);

  // X14: click-to-open — map a clicked marker point back to its trade index via
  // the point's customdata and hand it to the parent. Ignores clicks on the
  // equity/drawdown line traces (no customdata). A click inside a shaded fall
  // picks that fall, unless it is on a marker: Plotly names every point of the
  // clicked date, however far above or below.
  const handlePointClick = useCallback(
    (event: Record<string, unknown>) => {
      const points = (event?.points as ClickedPoint[] | undefined) ?? [];
      const at = minute(String(points[0]?.x ?? ""));
      const fall = onPickFall && falls?.find((f) => minute(f.start) <= at && at <= minute(f.end));
      const mouse = event?.event as MouseEvent | undefined;
      const marker = onSelectTrade && points.find((p) => typeof p.customdata === "number" && (!fall || onMarker(p, mouse)));
      if (marker) onSelectTrade(marker.customdata as number);
      // The second click of a double-click goes back to the whole run.
      else if (fall && mouse?.detail !== 2) onPickFall(fall.number);
    },
    [onSelectTrade, falls, onPickFall],
  );

  // G3: a drag picks the period, a double-click returns to the whole run.
  const handleRelayout = useCallback((event: Record<string, unknown>) => {
    if (!onRangeChange) return;
    const range = extractRelayoutRange(event);
    if (range === undefined) return;
    onRangeChange(range ? [day(range[0]), day(range[1])] : null);
  }, [onRangeChange]);

  // G3: one cursor for both charts. The hovered chart shows Plotly's own
  // hover; the other gets a cursor line at the same date (only its layout
  // changes, so the hovered chart keeps its hover label), and the readout
  // names the bar's numbers.
  const dateIndex = useMemo(() => new Map(winDates.map((d, i) => [d, i])), [winDates]);
  const hoverFrom = useCallback((source: "equity" | "dd") => (event: Record<string, unknown>) => {
    const points = (event?.points as Array<{ x?: unknown }> | undefined) ?? [];
    const x = points[0]?.x;
    const idx = x === undefined ? undefined : dateIndex.get(String(x));
    if (idx !== undefined) setHover({ idx, source, dates: winDates });
  }, [dateIndex, winDates]);
  const onEquityHover = useMemo(() => hoverFrom("equity"), [hoverFrom]);
  const onDdHover = useMemo(() => hoverFrom("dd"), [hoverFrom]);
  const onUnhover = useCallback(() => setHover(null), []);
  // A hover from before the window changed no longer names a bar.
  const hover = hoverState && hoverState.dates === winDates ? hoverState : null;
  const hoverIdx = hover?.idx ?? null;
  /** The cursor line for `chart`, when the other chart is hovered. */
  const cursorShape = useCallback((chart: "equity" | "dd") => {
    if (!hover || hover.source === chart) return [];
    return [{
      type: "line" as const, xref: "x" as const, yref: "paper" as const,
      x0: winDates[hover.idx], x1: winDates[hover.idx], y0: 0, y1: 1,
      line: { color: tokens.textMuted, width: 1, dash: "dot" as const },
    }];
  }, [hover, winDates, tokens]);
  const fallShapes = useMemo(() => (falls ?? []).map((f) => ({
    type: "rect" as const, xref: "x" as const, yref: "paper" as const, layer: "below" as const,
    x0: f.start, x1: f.end, y0: 0, y1: 1,
    fillcolor: `${tokens.negative}1f`, line: { width: 0 },
    label: { text: String(f.number), textposition: "top center" as const, font: { size: 11, color: tokens.negative } },
  })), [falls, tokens]);
  const unseenShape = useMemo(() => {
    const first = unseenFrom && winDates.find((d) => day(d) >= unseenFrom);
    return !first ? [] : [{
      type: "line" as const, xref: "x" as const, yref: "paper" as const, x0: first, x1: first, y0: 0, y1: 1,
      line: { color: tokens.exit, width: 1.5 },
      label: { text: "unseen from here", textposition: "end" as const, textangle: 0, xanchor: "right" as const, font: { size: 11, color: tokens.exit } },
    }];
  }, [unseenFrom, winDates, tokens]);
  const simulatedShape = useMemo(() => {
    const last = simulatedUntil && winDates.filter((d) => day(d) <= simulatedUntil).at(-1);
    return !last ? [] : [{
      type: "rect" as const, xref: "x" as const, yref: "paper" as const, layer: "below" as const, x0: winDates[0], x1: last, y0: 0, y1: 1,
      fillcolor: `${tokens.exit}1f`, line: { width: 0 },
      label: { text: "simulated history", textposition: "bottom left" as const, font: { size: 11, color: tokens.exit } },
    }];
  }, [simulatedUntil, winDates, tokens]);
  const equityLayoutShown = useMemo(() => {
    const shapes = [...simulatedShape, ...fallShapes, ...unseenShape, ...cursorShape("equity")];
    return shapes.length ? { ...equityLayout, shapes } : equityLayout;
  }, [equityLayout, cursorShape, fallShapes, unseenShape, simulatedShape]);
  const ddLayoutShown = useMemo(() => {
    const shapes = [...simulatedShape, ...fallShapes, ...cursorShape("dd")];
    return shapes.length ? { ...ddLayout, shapes } : ddLayout;
  }, [ddLayout, cursorShape, fallShapes, simulatedShape]);

  const readout = useMemo(() => {
    if (!equitySeries || !win || primaryKey === null) return null;
    const idx = hoverIdx ?? winDates.length - 1;
    const curve = equitySeries.curves[primaryKey] as number[];
    const value = curve[win.i0 + idx];
    const dd = drawdowns.find((d) => d.name === primaryKey)?.dd[idx];
    if (value === undefined) return null;
    return {
      date: winDates[idx],
      equity: money(value),
      change: typeof own[idx] === "number" ? signedPct(own[idx] - 100) : "—",
      dd: dd === undefined || dd === null ? "—" : `${dd.toFixed(2)}%`,
    };
  }, [equitySeries, win, primaryKey, hoverIdx, winDates, drawdowns, own]);

  const equityData = useMemo(
    () => [...otherTraces, ...equityTraces, ...tradeTraces],
    [otherTraces, equityTraces, tradeTraces],
  );

  // CSV export: the full-resolution curves as drawn, which the column says when a strategy's is not what it had.
  const fileName = (name: string) => {
    const by = scales.get(name);
    return by === undefined ? fileLabel(name) : `${fileLabel(name)} (same risk, x${by.toFixed(2)})`;
  };
  const equityCsv = () =>
    wideTable("date", shown.map(({ name, values }) => ({ name: fileName(name), x: winDates, y: values })));
  const drawdownData = () =>
    wideTable("date", drawdowns.map(({ name, dd }) => ({ name: fileName(name), x: winDates, y: dd })));

  if (!equitySeries) {
    return (
      <div className="flex items-center justify-center py-8 text-tiny text-slate-500">
        No equity data
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-0">
      {/* The space on the right is for the Falls and Trades buttons. */}
      <div className="flex flex-wrap items-center gap-x-3 pl-3 pr-36 pt-1 text-mini text-slate-500" data-testid="chart-readout">
        <Segmented
          ariaLabel="Equity scale"
          options={["lin", "log"] as const}
          value={log ? "log" : "lin"}
          onChange={(v) => setLog(v === "log")}
          label={(v) => (v === "lin" ? "Lin" : "Log")}
        />
        {canScale && (
          <span
            className="inline-flex items-center gap-1.5"
            title={"How the strategies are drawn beside the account. Only the picture changes, no result does.\n"
              + "As traded: the money each one really had.\n"
              + "Same risk: each one from the account's start, its returns multiplied (10 times at most) until it moves as much as the account."}
          >
            Strategies
            <Segmented
              ariaLabel="Strategy lines"
              options={STRATEGY_LINES}
              value={lines}
              onChange={setLines}
              label={(v) => STRATEGY_LINES_LABEL[v]}
            />
          </span>
        )}
        {readout && (
          <span className="font-mono tabular-nums">
            <span className="text-slate-300" data-readout="date">{day(readout.date)}</span>
            {" · equity "}<span className="text-slate-200" data-readout="equity">{readout.equity}</span>
            {" · "}<span data-readout="change">{readout.change}{equitySeries.of_allocation ? " of its allocation" : ""}</span>
            {` since ${rebase && win ? "the period start" : "the start"}`}
            {" · drawdown "}<span className="text-negative" data-readout="drawdown">{readout.dd}</span>
          </span>
        )}
        {onRangeChange && <span className="ml-auto text-slate-500 pointer-coarse:hidden">Drag on the chart to pick dates · double-click for all</span>}
      </div>
      <div role="group" aria-label="Curves shown" className="flex flex-wrap items-center gap-x-3 gap-y-0.5 px-3 pt-1 text-mini">
        {legend.map(({ name, label, color, dashed }) => (
          <button
            key={name}
            type="button"
            aria-pressed={!hidden.has(name)}
            title={hidden.has(name) ? "Show this curve" : "Hide this curve"}
            onClick={() => toggleCurve(name)}
            className={`flex items-center gap-1.5 cursor-pointer ${name === primaryKey && canScale ? "font-semibold " : ""}${hidden.has(name) ? "text-slate-500 line-through" : "text-slate-300 hover:text-slate-100"}`}
          >
            <span
              aria-hidden="true"
              className={`w-4 ${name === primaryKey && canScale ? "border-t-4" : "border-t-2"} ${hidden.has(name) ? "opacity-40" : ""}`}
              style={{ borderColor: color, borderTopStyle: dashed ? "dashed" : "solid" }}
            />
            {label}
          </button>
        ))}
      </div>
      {/* Equity curve */}
      <ChartPanel filename="equity-curve" data={equityCsv} imageLayout={IMAGE_LAYOUT}>
      <div
        data-chart-box
        className="h-[250px]"
        role="img"
        aria-label={`Equity curve over time for ${Object.keys(equitySeries.curves).join(", ")}`}
      >
        <Plot
          data={equityData}
          layout={equityLayoutShown}
          config={PLOT_CONFIG}
          style={{ width: "100%", height: "100%" }}
          onRelayout={handleRelayout}
          onClick={handlePointClick}
          onHover={onEquityHover}
          onUnhover={onUnhover}
        />
      </div>
      </ChartPanel>
      {/* Drawdown chart */}
      {showDrawdown && drawdownTraces.length > 0 && (
        <ChartPanel filename="drawdown" data={drawdownData} enlarge={false}>
        {equitySeries && saysPercentBase(equitySeries) && <div className="px-3 text-mini text-slate-500" data-testid="drawdown-base">{percentBaseLabel(equitySeries)}</div>}
        <div
          data-chart-box
          className="h-[120px]"
          role="img"
          aria-label="Drawdown over time (peak-to-trough decline)"
        >
          <Plot
            data={drawdownTraces}
            layout={ddLayoutShown}
            config={PLOT_CONFIG}
            style={{ width: "100%", height: "100%" }}
            onRelayout={handleRelayout}
            onClick={handlePointClick}
            onHover={onDdHover}
            onUnhover={onUnhover}
          />
        </div>
        </ChartPanel>
      )}
    </div>
  );
}
