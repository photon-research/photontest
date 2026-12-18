import { useMemo, useState, useCallback, useEffect } from "react";
import { Plot } from "@/plotly";
import type { EquitySeries, TradeRecord } from "@/types/run";
import { extractRelayoutRange } from "@/utils/normalize";
import { isBenchmark } from "@/utils/benchmarkStats";
import { downsampleXY } from "@/utils/downsample";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor, type Theme } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";
import { Segmented } from "@/components/compare/WorkbenchCharts";
import { wideTable } from "@/utils/chartData";
import { paletteFor } from "@/constants/seriesPalette";
import { useSettingsStore } from "@/stores/settingsStore";
import { distinctRunColors, useCompareStore } from "@/stores/compareStore";
import {
  ALL_PERIOD,
  curveOpening,
  day,
  primaryCurveKey,
  resolveWindow,
  windowDrawdown,
  windowValues,
  type ResultWindow,
} from "@/utils/resultPeriod";

const STRATEGY_PREFIX = /^Strategy:\s*/;

/** A sleeve curve ("Strategy: X") gives its strategy name; other curves give null. */
function sleeveName(curve: string): string | null {
  return STRATEGY_PREFIX.test(curve) ? legendLabel(curve.replace(STRATEGY_PREFIX, "")) : null;
}

/**
 * FF6(b): curve keys can carry a verbose internal suffix (e.g. "Momentum [alloc]")
 * that is noise in the legend. Trim a trailing bracketed tag so the legend shows
 * the clean strategy name. Benchmark detection still keys off the raw curve name,
 * so only the *displayed* label is shortened.
 */
function legendLabel(name: string): string {
  return name.replace(/\s*\[[^\]]*\]\s*$/, "").trim() || name;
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

function equityLayoutFor(theme: Theme, log: boolean, rebased: string | null) {
  return buildChartLayout(theme, {
    margin: { l: 55, r: 20, t: 15, b: 35 },
    xaxis: X_AXIS,
    yaxis: {
      gridwidth: 1, showgrid: true, zeroline: false, fixedrange: true, type: log ? ("log" as const) : ("linear" as const),
      ...(rebased ? { title: { text: `Growth of 100 from ${rebased}`, font: { size: 10 } } } : {}),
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

interface Props {
  equitySeries: EquitySeries | null;
  trades?: TradeRecord[];
  showTrades?: boolean;
  /** Render the internal drawdown panel. Defaults to true. */
  showDrawdown?: boolean;
  /** X14: click-to-open — invoked with the clicked marker's index into `trades`
   *  so the parent can open that trade (e.g. switch to the Trades tab + select). */
  onSelectTrade?: (tradeIndex: number) => void;
  /** G2: the pinned baseline run's account curve, drawn dashed behind this run. */
  baseline?: { name: string; dates: string[]; values: number[] } | null;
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
  equitySeries, trades, showTrades, showDrawdown = true, onSelectTrade, baseline, window: windowProp, onRangeChange, falls, onPickFall,
}: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const [log, setLog] = useState(false);
  // The hovered bar (index into the window) and the chart under the mouse.
  const [hoverState, setHover] = useState<{ idx: number; source: "equity" | "dd"; dates: string[] } | null>(null);
  // Curves switched off in the legend row, by curve name.
  const [hidden, setHidden] = useState<ReadonlySet<string>>(new Set());
  const palette = paletteFor(useSettingsStore((s) => s.colorBlindSafe));
  const strategyColors = useCompareStore((s) => s.strategyColors);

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

  // Sleeves get the colours the Strategies tab gives them: their name slots,
  // kept apart from each other and from the portfolio line (text colour). The
  // drawdown panel reuses the same colours.
  const sleeveNames = useMemo(
    () => Object.keys(equitySeries?.curves ?? {}).map(sleeveName).filter((n): n is string => n !== null),
    [equitySeries],
  );
  useEffect(() => {
    if (sleeveNames.length > 0) useCompareStore.getState().assignStrategyColors(sleeveNames);
  }, [sleeveNames]);
  const sleeveColors = useMemo(
    () => distinctRunColors(strategyColors, sleeveNames, palette, [tokens.text, tokens.chartBg]),
    [strategyColors, sleeveNames, palette, tokens],
  );
  const curveColor = useCallback(
    (curve: string) => {
      const sleeve = sleeveName(curve);
      return sleeve ? sleeveColors.get(sleeve) ?? tokens.text : tokens.text;
    },
    [sleeveColors, tokens],
  );

  /** Every curve's values inside the window (rebased for a part of the run). */
  const shown = useMemo(() => {
    if (!equitySeries || !win || primaryKey === null) return [] as { name: string; values: (number | null)[] }[];
    return Object.entries(equitySeries.curves).map(([name, values]) => {
      let opening = curveOpening(values, win, name === primaryKey);
      if (opening === null) {
        // No value before the period: the line starts level with the run's own, or
        // at the money it was bought with when it is bought inside the period.
        const first = values.findIndex((v, i) => i >= win.i0 && i <= win.i1 && v !== null);
        const own = equitySeries.curves[primaryKey][first];
        const bought = values.findIndex((v) => v !== null) === first && values[first] !== own;
        if (first >= 0 && own) opening = bought ? values[first] : (values[first]! * win.opening) / own;
      }
      return { name, values: windowValues(values, win, rebase ? opening : undefined) };
    });
  }, [equitySeries, win, primaryKey, rebase]);

  const equityTraces = useMemo(
    () => shown.map(({ name, values }) => {
      const { x, y } = downsampleXY(winDates, values);
      return {
        x,
        y,
        type: "scatter" as const,
        mode: "lines" as const,
        name: legendLabel(name),
        visible: !hidden.has(name),
        line: isBenchmark(name)
          ? { width: 1.5, dash: "dash" as const, color: tokens.benchmark }
          : { width: 1.5, color: curveColor(name) },
      };
    }),
    [shown, winDates, tokens, curveColor, hidden],
  );

  const baselineTraces = useMemo(() => {
    if (!baseline || baseline.values.length === 0 || !win) return [];
    // The baseline's own bars inside the window's dates, rebased like this run.
    const keep = baseline.dates.map((d, i) => [d, i] as const).filter(([d]) => day(d) >= win.start && day(d) <= win.end);
    if (keep.length === 0) return [];
    const firstIdx = keep[0][1];
    const opening = firstIdx > 0 ? baseline.values[firstIdx - 1] : baseline.values[0];
    const values = keep.map(([, i]) => baseline.values[i] * (rebase && opening ? 100 / opening : 1));
    const { x, y } = downsampleXY(keep.map(([d]) => d), values);
    return [{
      x,
      y,
      type: "scatter" as const,
      mode: "lines" as const,
      name: baseline.name,
      visible: !hidden.has(baseline.name),
      // Amber like the Baseline badge, so it is not mistaken for the grey benchmark.
      line: { width: 1.5, dash: "dash" as const, color: tokens.exit },
    }];
  }, [baseline, win, rebase, tokens, hidden]);

  const drawdowns = useMemo(() => {
    if (!equitySeries || !win) return [] as { name: string; dd: (number | null)[] }[];
    return Object.entries(equitySeries.curves).map(([name, values]) => ({
      name,
      dd: windowDrawdown(values, win, curveOpening(values, win, name === primaryKey)),
    }));
  }, [equitySeries, win, primaryKey]);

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
        name: legendLabel(name),
        visible: !hidden.has(name),
        fill: filled ? ("tozeroy" as const) : undefined,
        fillcolor: filled ? `${color}26` : undefined,
        line: isBenchmark(name)
          ? { width: 1, dash: "dash" as const, color: tokens.benchmark }
          : { color, width: 1 },
      };
    });
  }, [drawdowns, winDates, tokens, curveColor, hidden]);

  const legend = useMemo(
    () => [
      ...shown.map(({ name }) => ({
        name, label: legendLabel(name), dashed: isBenchmark(name), color: isBenchmark(name) ? tokens.benchmark : curveColor(name),
      })),
      ...(baseline && baselineTraces.length ? [{ name: baseline.name, label: baseline.name, dashed: true, color: tokens.exit }] : []),
    ],
    [shown, baseline, baselineTraces, tokens, curveColor],
  );
  const toggleCurve = (name: string) =>
    setHidden((current) => {
      const next = new Set(current);
      if (!next.delete(name)) next.add(name);
      return next;
    });

  const equityLayout = useMemo(
    () => equityLayoutFor(theme, log, rebase && win ? win.start : null),
    [theme, log, rebase, win],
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
        exitText.push(`${t.symbol} ${t.pnl >= 0 ? "+" : ""}${t.pnl.toFixed(0)} (${(t.pnl_pct * 100).toFixed(1)}%)`);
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
  const equityLayoutShown = useMemo(() => {
    const shapes = [...fallShapes, ...cursorShape("equity")];
    return shapes.length ? { ...equityLayout, shapes } : equityLayout;
  }, [equityLayout, cursorShape, fallShapes]);
  const ddLayoutShown = useMemo(() => {
    const shapes = [...fallShapes, ...cursorShape("dd")];
    return shapes.length ? { ...ddLayout, shapes } : ddLayout;
  }, [ddLayout, cursorShape, fallShapes]);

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
      change: win.opening ? signedPct((value / win.opening - 1) * 100) : "—",
      dd: dd === undefined || dd === null ? "—" : `${dd.toFixed(2)}%`,
    };
  }, [equitySeries, win, primaryKey, hoverIdx, winDates, drawdowns]);

  const equityData = useMemo(
    () => [...baselineTraces, ...equityTraces, ...tradeTraces],
    [baselineTraces, equityTraces, tradeTraces],
  );

  // CSV export: the full-resolution curves as drawn.
  const equityCsv = () =>
    wideTable("date", shown.map(({ name, values }) => ({ name: legendLabel(name), x: winDates, y: values })));
  const drawdownData = () =>
    wideTable("date", drawdowns.map(({ name, dd }) => ({ name: legendLabel(name), x: winDates, y: dd })));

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
        {readout && (
          <span className="font-mono tabular-nums">
            <span className="text-slate-300" data-readout="date">{day(readout.date)}</span>
            {" · equity "}<span className="text-slate-200" data-readout="equity">{readout.equity}</span>
            {" · "}<span data-readout="change">{readout.change}</span>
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
            className={`flex items-center gap-1.5 cursor-pointer ${hidden.has(name) ? "text-slate-500 line-through" : "text-slate-300 hover:text-slate-100"}`}
          >
            <span
              aria-hidden="true"
              className={`w-4 border-t-2 ${hidden.has(name) ? "opacity-40" : ""}`}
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
