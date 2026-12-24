import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import type { OhlcBar, TradeRecord } from "@/types/run";

// --- mock lightweight-charts v5 module ---
// Hoisted so the (hoisted) vi.mock factory can reference the spies safely.
// Each addSeries call returns a fresh series stub recording its own setData calls,
// keyed by the series definition's __brand so tests can find the volume series.
const { fitContent, remove, addSeries, createSeriesMarkers, setMarkers, seriesByBrand, takeScreenshot } =
  vi.hoisted(() => {
    const setMarkers = vi.fn();
    const seriesByBrand: Record<string, { setData: ReturnType<typeof import("vitest").vi.fn> }> = {};
    return {
      takeScreenshot: vi.fn(() => ({ toBlob: (cb: (blob: Blob | null) => void) => cb(new Blob(["png"])) })),
      fitContent: vi.fn(),
      remove: vi.fn(),
      createSeriesMarkers: vi.fn(() => ({ setMarkers })),
      setMarkers,
      seriesByBrand,
      addSeries: vi.fn((definition: { __brand?: string }) => {
        const stub = { setData: vi.fn(), applyOptions: vi.fn(), priceScale: vi.fn(() => ({ applyOptions: vi.fn() })) };
        if (definition?.__brand) seriesByBrand[definition.__brand] = stub;
        return stub;
      }),
    };
  });

// Convenience: the candlestick series stub created by the last render.
const candleSeries = () => seriesByBrand["Candlestick"];
const volumeSeries = () => seriesByBrand["Histogram"];

vi.mock("lightweight-charts", () => ({
  createChart: vi.fn(() => ({
    addSeries,
    remove,
    takeScreenshot,
    timeScale: () => ({ fitContent }),
    priceScale: () => ({ applyOptions: () => undefined }),
  })),
  CandlestickSeries: { __brand: "Candlestick" },
  HistogramSeries: { __brand: "Histogram" },
  createSeriesMarkers,
}));

vi.mock("@/stores/themeStore", () => ({
  useThemeStore: (sel: (s: { theme: string }) => unknown) => sel({ theme: "dark" }),
}));

vi.mock("@/utils/download", () => ({ downloadBlob: vi.fn() }));
vi.mock("@/utils/csv", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/csv")>()),
  downloadCsv: vi.fn(),
}));

import { downloadBlob } from "@/utils/download";
import { downloadCsv } from "@/utils/csv";
import TradeChart, { buildTradeMarkers, resolveTradeTime, tradeChartTable } from "../TradeChart";

const BARS: OhlcBar[] = [
  { time: "2020-01-02", open: 100, high: 102, low: 99, close: 101, volume: 1000 },
  { time: "2020-01-03", open: 101, high: 103, low: 100, close: 102, volume: 1200 },
  { time: "2020-01-06", open: 102, high: 105, low: 101, close: 104, volume: 1500 },
];

// A full ordered date axis (equity_series.dates) that integer indices point into.
// Indices 20 / 22 below resolve to these dates.
const EQUITY_DATES: string[] = Array.from({ length: 30 }, (_, i) => {
  // 2020-01-01 + i days, simple ISO date strings.
  const d = new Date(Date.UTC(2020, 0, 1 + i));
  return d.toISOString().slice(0, 10);
});

// Legacy / synthetic shape: string dates.
const TRADE: TradeRecord = {
  symbol: "SPY",
  strategy_name: "Alpha",
  side: "long",
  entry_date: "2020-01-02",
  exit_date: "2020-01-06",
  entry_price: 100,
  exit_price: 104,
  pnl: 400,
  pnl_pct: 0.04,
  bars_held: 3,
};

// REALISTIC shape from a real backtest: integer bar indices, with *_idx mirrors.
const REAL_TRADE: TradeRecord = {
  symbol: "QQQ",
  strategy_name: "Alpha",
  side: "long",
  entry_date: 20,
  exit_date: 22,
  entry_date_idx: 20,
  exit_date_idx: 22,
  entry_price: 200,
  exit_price: 210,
  pnl: 1000,
  pnl_pct: 0.05,
  bars_held: 2,
};

// Bars covering the real trade's resolved dates (equityDates[20], [22]).
const REAL_BARS: OhlcBar[] = [
  { time: EQUITY_DATES[20], open: 200, high: 205, low: 199, close: 202, volume: 1000 },
  { time: EQUITY_DATES[21], open: 202, high: 206, low: 201, close: 204, volume: 1100 },
  { time: EQUITY_DATES[22], open: 204, high: 212, low: 203, close: 210, volume: 1300 },
];

beforeEach(() => {
  addSeries.mockClear();
  createSeriesMarkers.mockClear();
  setMarkers.mockClear();
  remove.mockClear();
  fitContent.mockClear();
  for (const k of Object.keys(seriesByBrand)) delete seriesByBrand[k];
});

describe("TradeChart", () => {
  it("creates a candlestick series and calls setData with mapped bars", () => {
    render(<TradeChart bars={BARS} trade={TRADE} />);
    expect(addSeries).toHaveBeenCalledWith(
      expect.objectContaining({ __brand: "Candlestick" }),
      expect.any(Object),
    );
    const setData = candleSeries().setData;
    expect(setData).toHaveBeenCalledTimes(1);
    const candles = setData.mock.calls[0][0];
    expect(candles).toHaveLength(3);
    expect(candles[0]).toMatchObject({ time: "2020-01-02", open: 100, close: 101 });
  });

  // X14: a volume histogram is drawn under the candles, on its own overlay scale,
  // colored up/down per bar. Bars without volume contribute a 0 (no NaN/undefined).
  it("creates a volume histogram series and sets per-bar volume data", () => {
    render(<TradeChart bars={BARS} trade={TRADE} />);
    expect(addSeries).toHaveBeenCalledWith(
      expect.objectContaining({ __brand: "Histogram" }),
      expect.any(Object),
    );
    const vol = volumeSeries();
    expect(vol).toBeTruthy();
    expect(vol.setData).toHaveBeenCalledTimes(1);
    const points = vol.setData.mock.calls[0][0];
    expect(points).toHaveLength(3);
    expect(points[0]).toMatchObject({ time: "2020-01-02", value: 1000 });
    // Each point carries a color (up/down) so the histogram is readable.
    expect(typeof points[0].color).toBe("string");
  });

  it("sets entry + exit markers built from the trade", () => {
    render(<TradeChart bars={BARS} trade={TRADE} />);
    expect(setMarkers).toHaveBeenCalled();
    const markers = setMarkers.mock.calls.at(-1)![0];
    expect(markers).toHaveLength(2);
    const entry = markers.find((m: { time: string }) => m.time === "2020-01-02");
    const exit = markers.find((m: { time: string }) => m.time === "2020-01-06");
    expect(entry).toMatchObject({ position: "belowBar", shape: "arrowUp" });
    expect(exit).toMatchObject({ position: "aboveBar", shape: "arrowDown" });
  });

  it("resolves integer bar-index marker times via equityDates (real-data shape)", () => {
    render(
      <TradeChart bars={REAL_BARS} trade={REAL_TRADE} equityDates={EQUITY_DATES} />,
    );
    expect(setMarkers).toHaveBeenCalled();
    const markers = setMarkers.mock.calls.at(-1)![0];
    expect(markers).toHaveLength(2);
    const times = markers.map((m: { time: string }) => m.time);
    // Markers must land on the real dates, NOT the raw integers 20 / 22.
    expect(times).toEqual([EQUITY_DATES[20], EQUITY_DATES[22]]);
    expect(times).not.toContain(20);
    expect(times).not.toContain(22);
  });

  it("replaces the markers of the trade before", () => {
    const { rerender } = render(<TradeChart bars={BARS} trade={TRADE} />);
    rerender(<TradeChart bars={BARS} trade={{ ...TRADE, entry_date: "2020-01-03" }} />);
    expect(createSeriesMarkers).toHaveBeenCalledTimes(1); // each call would add a set beside the old one
    expect(setMarkers.mock.calls.at(-1)![0].map((m: { time: string }) => m.time)).toEqual(["2020-01-03", "2020-01-06"]);
  });

  it("cleans up the chart on unmount", () => {
    const { unmount } = render(<TradeChart bars={BARS} trade={TRADE} />);
    unmount();
    expect(remove).toHaveBeenCalled();
  });

  // L3: per-trade depth (Qty / worst / best / profit over worst) shown as a DOM overlay on the chart
  // (not painted into the canvas) so it reads alongside the price action.
  it("shows a depth overlay with quantity, worst and best point when present", () => {
    const trade: TradeRecord = {
      ...TRADE, quantity: 50, worst_point: -250, best_point: 1200, r_multiple: 4,
    };
    const { getByTestId } = render(<TradeChart bars={BARS} trade={trade} />);
    const info = getByTestId("trade-depth-info");
    const text = info.textContent ?? "";
    expect(text).toContain("50"); // qty
    expect(text).toContain("-250"); 
    expect(text).toContain("1,200"); 
    expect(text).toContain("4.00x"); 
  });

  it("omits the depth overlay entirely when the trade has no depth fields", () => {
    const { queryByTestId } = render(<TradeChart bars={BARS} trade={TRADE} />);
    expect(queryByTestId("trade-depth-info")).toBeNull();
  });

  it("renders a dash for a null r_multiple in the depth overlay (no NaN)", () => {
    const trade: TradeRecord = {
      ...TRADE, quantity: 50, worst_point: 0, best_point: 1200, r_multiple: null,
    };
    const { getByTestId } = render(<TradeChart bars={BARS} trade={trade} />);
    const text = getByTestId("trade-depth-info").textContent ?? "";
    expect(text).not.toContain("NaN");
    expect(text).toContain("—");
  });
});

describe("buildTradeMarkers", () => {
  const tokens = {
    background: "",
    textColor: "",
    gridColor: "",
    upColor: "",
    downColor: "",
    entryColor: "#blue",
    exitColor: "#orange",
  };

  it("produces entry-below and exit-above markers sorted by time", () => {
    const markers = buildTradeMarkers(TRADE, tokens, undefined, BARS);
    expect(markers.map((m) => m.time)).toEqual(["2020-01-02", "2020-01-06"]);
    expect(markers[0]).toMatchObject({
      position: "belowBar",
      shape: "arrowUp",
      color: "#blue",
    });
    expect(markers[1]).toMatchObject({
      position: "aboveBar",
      shape: "arrowDown",
      color: "#orange",
    });
  });

  it("resolves integer bar-index trades to dates from equityDates", () => {
    const markers = buildTradeMarkers(REAL_TRADE, tokens, EQUITY_DATES, REAL_BARS);
    expect(markers.map((m) => m.time)).toEqual([EQUITY_DATES[20], EQUITY_DATES[22]]);
  });

  it("skips markers it cannot resolve (bare integer with no axis)", () => {
    const orphan: TradeRecord = { ...REAL_TRADE, entry_date_idx: undefined, exit_date_idx: undefined };
    // No equityDates → bare numbers 20/22 are UNIX-timestamp traps; both skipped.
    const markers = buildTradeMarkers(orphan, tokens, undefined, REAL_BARS);
    expect(markers).toHaveLength(0);
  });
});

describe("resolveTradeTime", () => {
  it("uses a string date that matches a bar time as-is", () => {
    expect(resolveTradeTime("2020-01-02", undefined, undefined, BARS)).toBe("2020-01-02");
  });

  it("resolves a valid *_idx into equityDates", () => {
    expect(resolveTradeTime(20, 20, EQUITY_DATES, [])).toBe(EQUITY_DATES[20]);
  });

  it("resolves a bare integer dateField via equityDates when no idx given", () => {
    expect(resolveTradeTime(22, undefined, EQUITY_DATES, [])).toBe(EQUITY_DATES[22]);
  });

  it("normalizes a usable non-matching date string", () => {
    expect(resolveTradeTime("2021-05-10T00:00:00Z", undefined, undefined, BARS)).toBe("2021-05-10");
  });

  it("returns null for a bare integer with no axis (no bogus marker)", () => {
    expect(resolveTradeTime(20, undefined, undefined, BARS)).toBeNull();
  });

  it("returns null for an out-of-range index", () => {
    expect(resolveTradeTime(999, 999, EQUITY_DATES, [])).toBeNull();
  });
});

describe("TradeChart export", () => {
  it("exports PNG from the chart screenshot and offers no SVG", () => {
    render(<TradeChart bars={BARS} trade={TRADE} />);
    fireEvent.click(screen.getByRole("button", { name: "Export chart" }));
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual(["PNG", "Save data CSV"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "PNG" }));
    expect(takeScreenshot).toHaveBeenCalled();
    expect(downloadBlob).toHaveBeenCalledWith("trade-SPY.png", expect.any(Blob));
  });

  it("saves the bars with entry and exit markers as CSV", () => {
    render(<TradeChart bars={BARS} trade={TRADE} />);
    fireEvent.click(screen.getByRole("button", { name: "Export chart" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Save data CSV" }));
    expect(downloadCsv).toHaveBeenCalledWith(
      "trade-SPY.csv",
      ["time", "open", "high", "low", "close", "volume", "marker"],
      [
        ["2020-01-02", "100", "102", "99", "101", "1000", "Entry 100.00"],
        ["2020-01-03", "101", "103", "100", "102", "1200", ""],
        ["2020-01-06", "102", "105", "101", "104", "1500", "Exit 104.00"],
      ],
    );
  });

  it("gives a marker off the bar axis its own row", () => {
    const table = tradeChartTable(BARS.slice(0, 1), [
      { time: "2020-02-01" as never, position: "aboveBar", shape: "arrowDown", color: "#f00", text: "Exit 1" },
    ]);
    expect(table.rows[1]).toEqual(["2020-02-01", null, null, null, null, null, "Exit 1"]);
  });
});
