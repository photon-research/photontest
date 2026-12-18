import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

// Mock Plotly — it needs real DOM APIs unavailable in happy-dom.
// Expose onClick so click-to-open can be exercised: clicking the chart node fires
// the component's onClick with a synthetic Plotly event read from data-click-event.
vi.mock("react-plotly.js/factory", () => ({
  default: () => {
    return function MockPlot(props: {
      "data-testid"?: string;
      data: unknown[];
      onClick?: (e: unknown) => void;
    }) {
      return (
        <div
          data-testid="plotly-chart"
          data-traces={JSON.stringify(props.data)}
          onClick={(e) => {
            const raw = (e.target as HTMLElement).getAttribute("data-click-event");
            if (props.onClick && raw) props.onClick(JSON.parse(raw));
          }}
        />
      );
    };
  },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

vi.mock("@/utils/csv", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/csv")>()),
  downloadCsv: vi.fn(),
}));

import { downloadCsv } from "@/utils/csv";
import EquityCurve from "../EquityCurve";
import { NEAR_COLOR_DELTA, useCompareStore } from "@/stores/compareStore";
import { SERIES_PALETTE } from "@/constants/seriesPalette";
import { deltaE } from "@/utils/colorDistance";
import { useThemeStore } from "@/stores/themeStore";

const EQUITY_SERIES = {
  dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
  curves: { Combined: [100000, 100500, 101000] },
  drawdowns: { Combined: [0.0, -0.002, -0.001] },
};

describe("EquityCurve", () => {
  it("renders plotly charts", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} />);
    const charts = screen.getAllByTestId("plotly-chart");
    expect(charts.length).toBeGreaterThanOrEqual(1);
  });

  it("renders nothing when equitySeries is null", () => {
    const { container } = render(<EquityCurve equitySeries={null} />);
    expect(container.querySelector("[data-testid='plotly-chart']")).toBeNull();
    expect(screen.getByText("No equity data")).toBeTruthy();
  });

  it("passes Combined curve as trace data", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    expect(traces[0].y).toEqual([100000, 100500, 101000]);
  });

  it("renders the internal drawdown panel by default (two charts)", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} />);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(2);
  });

  it("omits the internal drawdown panel when showDrawdown is false (one chart)", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} showDrawdown={false} />);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(1);
  });

  // L12 — accessibility: canvas charts are opaque to AT, so wrappers carry an
  // img role + descriptive label.
  it("exposes the equity chart with an img role and accessible label", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} showDrawdown={false} />);
    expect(screen.getByRole("img", { name: /equity curve/i })).toBeTruthy();
  });

  it("exposes the drawdown panel with an img role and accessible label", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} />);
    expect(screen.getByRole("img", { name: /drawdown/i })).toBeTruthy();
  });

  // FF6(b): legend labels are trimmed of verbose suffixes like " [alloc]" so the
  // legend shows the clean strategy name instead of an internal-curve tag.
  it("trims a verbose [alloc] suffix from the legend label", () => {
    const series = {
      dates: ["2020-01-02", "2020-01-03"],
      curves: { "Momentum [alloc]": [100, 110] },
      drawdowns: { "Momentum [alloc]": [0, -0.01] },
    };
    render(<EquityCurve equitySeries={series} showDrawdown={false} />);
    const chart = screen.getAllByTestId("plotly-chart")[0];
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces[0].name).toBe("Momentum");
  });

  it("keeps a plain strategy name unchanged in the legend label", () => {
    const series = {
      dates: ["2020-01-02", "2020-01-03"],
      curves: { Combined: [100, 110] },
      drawdowns: { Combined: [0, -0.01] },
    };
    render(<EquityCurve equitySeries={series} showDrawdown={false} />);
    const chart = screen.getAllByTestId("plotly-chart")[0];
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces[0].name).toBe("Combined");
  });
});

describe("EquityCurve sleeve colours", () => {
  const series = {
    dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
    curves: {
      Combined: [100, 98, 101],
      "Strategy: Alpha": [50, 49, 51],
      "Strategy: Beta": [50, 49, 50],
    },
    drawdowns: {},
  };

  it("draws each sleeve's drawdown in its equity colour, not one red", () => {
    render(<EquityCurve equitySeries={series} />);
    const [equity, drawdown] = screen.getAllByTestId("plotly-chart").map(
      (c) => JSON.parse(c.getAttribute("data-traces") || "[]") as { name: string; line: { color: string }; fill?: string }[],
    );
    const eq = Object.fromEntries(equity.map((t) => [t.name, t.line.color]));
    const dd = Object.fromEntries(drawdown.map((t) => [t.name, t.line.color]));
    expect(dd).toEqual(eq);
    expect(new Set(Object.values(dd)).size).toBe(3);
    expect(drawdown.filter((t) => t.fill).map((t) => t.name)).toEqual(["Combined"]);
  });

  it("never draws a sleeve in a colour that fades into the paper background", () => {
    useThemeStore.setState({ theme: "paper" });
    useCompareStore.setState({ strategyColors: { Alpha: SERIES_PALETTE.indexOf("#e2e8f0"), Beta: 0 } });
    render(<EquityCurve equitySeries={series} />);
    const equity = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]") as { name: string; line: { color: string } }[];
    const alpha = equity.find((t) => t.name === "Strategy: Alpha")!.line.color;
    expect(deltaE(alpha, "#FBF8F2")).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
    useThemeStore.setState({ theme: "light" });
  });

  it("never draws a sleeve in the portfolio line's grey", () => {
    useThemeStore.setState({ theme: "dark" });
    useCompareStore.setState({ strategyColors: { Alpha: SERIES_PALETTE.indexOf("#e2e8f0"), Beta: 0 } });
    render(<EquityCurve equitySeries={series} />);
    const equity = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]") as { name: string; line: { color: string } }[];
    const alpha = equity.find((t) => t.name === "Strategy: Alpha")!.line.color;
    const combined = equity.find((t) => t.name === "Combined")!.line.color;
    expect(combined).toBe("#c0c0d0");
    expect(deltaE(alpha, combined)).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
    useThemeStore.setState({ theme: "light" });
  });

  it("gives two sleeves on the same name slot two different colours", () => {
    useCompareStore.setState({ strategyColors: { Alpha: 5, Beta: 5 } });
    render(<EquityCurve equitySeries={series} />);
    const equity = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]") as { name: string; line: { color: string } }[];
    const color = (n: string) => equity.find((t) => t.name === n)!.line.color;
    expect(deltaE(color("Strategy: Alpha"), color("Strategy: Beta"))).toBeGreaterThanOrEqual(NEAR_COLOR_DELTA);
  });

  it("keeps a lone curve's drawdown red", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} />);
    const drawdown = JSON.parse(screen.getAllByTestId("plotly-chart")[1].getAttribute("data-traces") || "[]");
    expect(["#ef4444", "#dc2626"]).toContain(drawdown[0].line.color); // tokens.negative (dark or light)
  });
});

const TRADES = [
  { symbol: "SPY", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-06",
    entry_price: 300, exit_price: 310, pnl: 1000, pnl_pct: 0.033, bars_held: 3, strategy_name: "RSI" },
];

describe("EquityCurve trade markers", () => {
  it("adds entry and exit scatter traces when showTrades is true", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={TRADES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const tradeTraces = traces.filter((t: { name?: string }) =>
      t.name === "Entries" || t.name === "Exits"
    );
    expect(tradeTraces).toHaveLength(2);
  });

  it("does not add trade traces when showTrades is false", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={TRADES} showTrades={false} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const tradeTraces = traces.filter((t: { name?: string }) =>
      t.name === "Entries" || t.name === "Exits"
    );
    expect(tradeTraces).toHaveLength(0);
  });

  it("places markers for numeric bar indices on those bars' dates", () => {
    // Real runs send integer bar indices (A5-03): 0 and 1 must land on the first
    // and second dates, not be compared as text with the ISO date axis.
    const indexed = [{ ...TRADES[0], entry_date: 0, exit_date: 1, entry_date_idx: 0, exit_date_idx: 1 }];
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={indexed} showTrades={true} />);
    const traces = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]");
    expect(traces.find((t: { name?: string }) => t.name === "Entries").x).toEqual(["2020-01-02"]);
    expect(traces.find((t: { name?: string }) => t.name === "Exits").x).toEqual(["2020-01-03"]);
  });

  it("does not add trade traces when trades is undefined", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const tradeTraces = traces.filter((t: { name?: string }) =>
      t.name === "Entries" || t.name === "Exits"
    );
    expect(tradeTraces).toHaveLength(0);
  });
});

// X14: exit markers are colored by win/loss (per-point), and clicking a marker
// opens that trade via onSelectTrade(originalTradeIndex).
const MIXED_TRADES = [
  // winner (pnl > 0) at index 0
  { symbol: "SPY", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-03",
    entry_price: 300, exit_price: 310, pnl: 1000, pnl_pct: 0.033, bars_held: 1, strategy_name: "RSI" },
  // loser (pnl < 0) at index 1
  { symbol: "QQQ", side: "long", entry_date: "2020-01-03", exit_date: "2020-01-06",
    entry_price: 200, exit_price: 190, pnl: -500, pnl_pct: -0.05, bars_held: 2, strategy_name: "RSI" },
];

describe("EquityCurve win/loss-colored markers + click-to-open (X14)", () => {
  it("colors each exit marker by win/loss (per-point marker colors)", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const exits = traces.find((t: { name?: string }) => t.name === "Exits");
    expect(exits).toBeTruthy();
    // marker.color is a per-point array, two distinct colors (winner vs loser).
    expect(Array.isArray(exits.marker.color)).toBe(true);
    expect(exits.marker.color).toHaveLength(2);
    expect(exits.marker.color[0]).not.toBe(exits.marker.color[1]);
  });

  it("tags each marker point with its original trade index via customdata", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const exits = traces.find((t: { name?: string }) => t.name === "Exits");
    expect(exits.customdata).toEqual([0, 1]);
  });

  it("fires onSelectTrade with the clicked marker's trade index", () => {
    const onSelectTrade = vi.fn();
    render(
      <EquityCurve
        equitySeries={EQUITY_SERIES}
        trades={MIXED_TRADES}
        showTrades={true}
        onSelectTrade={onSelectTrade}
      />,
    );
    const chart = screen.getAllByTestId("plotly-chart")[0];
    // Simulate a Plotly click on the second exit marker (trade index 1).
    chart.setAttribute(
      "data-click-event",
      JSON.stringify({ points: [{ customdata: 1 }] }),
    );
    fireEvent.click(chart);
    expect(onSelectTrade).toHaveBeenCalledWith(1);
  });

  it("does not throw when clicked without onSelectTrade", () => {
    render(<EquityCurve equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
    const chart = screen.getAllByTestId("plotly-chart")[0];
    chart.setAttribute("data-click-event", JSON.stringify({ points: [{ customdata: 0 }] }));
    expect(() => fireEvent.click(chart)).not.toThrow();
  });
});

describe("EquityCurve export", () => {
  it("saves the full-resolution curves, not the downsampled trace", () => {
    const n = 6000;
    const dates = Array.from({ length: n }, (_, i) => new Date(Date.UTC(2000, 0, 1 + i)).toISOString().slice(0, 10));
    const curve = dates.map((_, i) => 100000 + i);
    render(<EquityCurve equitySeries={{ dates, curves: { "Momentum [alloc]": curve } }} />);
    const traces = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]");
    expect(traces[0].x.length).toBeLessThan(n);
    fireEvent.click(screen.getAllByRole("button", { name: "Export chart" })[0]);
    fireEvent.click(screen.getByRole("menuitem", { name: "Save data CSV" }));
    const [filename, headers, rows] = vi.mocked(downloadCsv).mock.calls[0];
    expect(filename).toBe("equity-curve.csv");
    expect(headers).toEqual(["date", "Momentum"]);
    expect(rows).toHaveLength(n);
    expect(rows[n - 1]).toEqual([dates[n - 1], String(100000 + n - 1)]);
  });
});
