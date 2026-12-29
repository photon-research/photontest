import { beforeEach, describe, it, expect, vi } from "vitest";
import { act, render, screen, fireEvent } from "@testing-library/react";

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
import { useSettingsStore } from "@/stores/settingsStore";

const EQUITY_SERIES = {
  dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
  curves: { Combined: [100000, 100500, 101000] },
};

describe("EquityCurve", () => {
  it("renders plotly charts", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} />);
    const charts = screen.getAllByTestId("plotly-chart");
    expect(charts.length).toBeGreaterThanOrEqual(1);
  });

  it("renders nothing when equitySeries is null", () => {
    const { container } = render(<EquityCurve script="s1" equitySeries={null} />);
    expect(container.querySelector("[data-testid='plotly-chart']")).toBeNull();
    expect(screen.getByText("No equity data")).toBeTruthy();
  });

  it("passes Combined curve as trace data", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    expect(traces[0].y).toEqual([100000, 100500, 101000]);
  });

  it("draws the account after tax as one more line, named above the chart", () => {
    const afterTax = { name: "After tax", dates: EQUITY_SERIES.dates, values: [100000, 100500, 99000], earned: { returns: [0, 0.005, -0.0149], added: false } };
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} afterTax={afterTax} />);
    const traces = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]");
    expect(traces.map((t: { name: string }) => t.name)).toEqual(["After tax", "Account"]);
    expect(traces[0].y).toEqual([100000, 100500, 99000]);
    expect(screen.getByRole("button", { name: "After tax" })).toBeTruthy();
  });

  it("renders the internal drawdown panel by default (two charts)", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} />);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(2);
  });

  it("omits the internal drawdown panel when showDrawdown is false (one chart)", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} showDrawdown={false} />);
    expect(screen.getAllByTestId("plotly-chart")).toHaveLength(1);
  });

  // L12 — accessibility: canvas charts are opaque to AT, so wrappers carry an
  // img role + descriptive label.
  it("exposes the equity chart with an img role and accessible label", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} showDrawdown={false} />);
    expect(screen.getByRole("img", { name: /equity curve/i })).toBeTruthy();
  });

  it("exposes the drawdown panel with an img role and accessible label", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} />);
    expect(screen.getByRole("img", { name: /drawdown/i })).toBeTruthy();
  });

  // FF6(b): legend labels are trimmed of verbose suffixes like " [alloc]" so the
  // legend shows the clean strategy name instead of an internal-curve tag.
  it("trims a verbose [alloc] suffix from the legend label", () => {
    const series = {
      dates: ["2020-01-02", "2020-01-03"],
      curves: { "Momentum [alloc]": [100, 110] },
    };
    render(<EquityCurve script="s1" equitySeries={series} showDrawdown={false} />);
    const chart = screen.getAllByTestId("plotly-chart")[0];
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces[0].name).toBe("Momentum");
  });

  it("calls the whole book Account", () => {
    const series = {
      dates: ["2020-01-02", "2020-01-03"],
      curves: { Combined: [100, 110] },
    };
    render(<EquityCurve script="s1" equitySeries={series} showDrawdown={false} />);
    const chart = screen.getAllByTestId("plotly-chart")[0];
    const traces = JSON.parse(chart.getAttribute("data-traces") || "[]");
    expect(traces[0].name).toBe("Account");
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
  };

  it("draws each sleeve's drawdown in its equity colour, not one red", () => {
    render(<EquityCurve script="s1" equitySeries={series} />);
    const [equity, drawdown] = screen.getAllByTestId("plotly-chart").map(
      (c) => JSON.parse(c.getAttribute("data-traces") || "[]") as { name: string; line: { color: string }; fill?: string }[],
    );
    const eq = Object.fromEntries(equity.map((t) => [t.name, t.line.color]));
    const dd = Object.fromEntries(drawdown.map((t) => [t.name, t.line.color]));
    expect(dd).toEqual(eq);
    expect(new Set(Object.values(dd)).size).toBe(3);
    expect(drawdown.filter((t) => t.fill).map((t) => t.name)).toEqual(["Account"]);
  });

  const colors = () => {
    const traces = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]") as { name: string; line: { color: string } }[];
    return Object.fromEntries(traces.map((t) => [t.name, t.line.color]));
  };

  it("keeps a strategy's colour when a benchmark joins, in another theme and in another run of the script", () => {
    useCompareStore.setState({ strategyColors: {} });
    const { rerender } = render(<EquityCurve script="s1" equitySeries={series} />);
    const { Alpha, Beta } = colors();
    expect([Alpha, Beta]).toEqual([SERIES_PALETTE[0], SERIES_PALETTE[1]]);
    const other = { ...series, curves: { Combined: [100, 98, 101], "Benchmark: SPY": [100, 101, 102], "Strategy: New": [1, 2, 3], "Strategy: Beta": [50, 49, 50] } };
    act(() => useThemeStore.setState({ theme: "dark" }));
    rerender(<EquityCurve script="s1" equitySeries={other} />);
    expect(colors().Beta).toBe(Beta);
    expect(colors().New).toBe(SERIES_PALETTE[2]);
    act(() => useThemeStore.setState({ theme: "light" }));
  });

  it("shows the account alone when no strategy ever held anything", () => {
    render(<EquityCurve script="s1" equitySeries={{ dates: ["2020-01-02", "2020-01-03"], curves: { Combined: [100, 100], "Strategy: A [alloc]": [50, 50], "Strategy: B [alloc]": [50, 50] } }} />);
    expect(Object.keys(colors())).toEqual(["Account"]);
    expect(JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-layout")!).yaxis.rangemode).toBe("tozero");
  });

  it("keeps a lone curve's drawdown red", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} />);
    const drawdown = JSON.parse(screen.getAllByTestId("plotly-chart")[1].getAttribute("data-traces") || "[]");
    expect(["#ef4444", "#b91c1c"]).toContain(drawdown[0].line.color); // tokens.negative (dark or light)
  });
});

const TRADES = [
  { symbol: "SPY", side: "long", entry_date: "2020-01-02", exit_date: "2020-01-06",
    entry_price: 300, exit_price: 310, pnl: 1000, pnl_pct: 0.033, bars_held: 3, strategy_name: "RSI" },
];

describe("EquityCurve trade markers", () => {
  it("adds entry and exit scatter traces when showTrades is true", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={TRADES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const tradeTraces = traces.filter((t: { name?: string }) =>
      t.name === "Entries" || t.name === "Exits"
    );
    expect(tradeTraces).toHaveLength(2);
  });

  it("does not add trade traces when showTrades is false", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={TRADES} showTrades={false} />);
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
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={indexed} showTrades={true} />);
    const traces = JSON.parse(screen.getAllByTestId("plotly-chart")[0].getAttribute("data-traces") || "[]");
    expect(traces.find((t: { name?: string }) => t.name === "Entries").x).toEqual(["2020-01-02"]);
    expect(traces.find((t: { name?: string }) => t.name === "Exits").x).toEqual(["2020-01-03"]);
  });

  it("does not add trade traces when trades is undefined", () => {
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} showTrades={true} />);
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
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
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
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
    const charts = screen.getAllByTestId("plotly-chart");
    const traces = JSON.parse(charts[0].getAttribute("data-traces") || "[]");
    const exits = traces.find((t: { name?: string }) => t.name === "Exits");
    expect(exits.customdata).toEqual([0, 1]);
  });

  it("fires onSelectTrade with the clicked marker's trade index", () => {
    const onSelectTrade = vi.fn();
    render(
      <EquityCurve script="s1"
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
    render(<EquityCurve script="s1" equitySeries={EQUITY_SERIES} trades={MIXED_TRADES} showTrades={true} />);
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
    render(<EquityCurve script="s1" equitySeries={{ dates, curves: { "Momentum [alloc]": curve } }} />);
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

describe("EquityCurve strategy lines", () => {
  // Alpha has a tenth of the account and moves half as much as it.
  const series = {
    dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
    curves: { Combined: [1000, 1020, 1000], "Strategy: Alpha [alloc]": [100, 110, 100], "Strategy: Beta [alloc]": [900, 910, 900] },
    returns: { Combined: [0, 0.02, -0.02], "Strategy: Alpha [alloc]": [0, 0.01, -0.01], "Strategy: Beta [alloc]": [0, 0.04, -0.04] },
  };
  type Trace = { name: string; y: number[] };
  const chart = (i: number) => JSON.parse(screen.getAllByTestId("plotly-chart")[i].getAttribute("data-traces") || "[]") as Trace[];
  const button = (name: string) => screen.getByRole("radio", { name });
  beforeEach(() => useSettingsStore.setState({ strategyLines: "money" }));

  it("draws the money each strategy had until another view is picked", () => {
    render(<EquityCurve script="s1" equitySeries={series} />);
    expect(chart(0).map((t) => [t.name, t.y])).toEqual([["Account", [1000, 1020, 1000]], ["Alpha", [100, 110, 100]], ["Beta", [900, 910, 900]]]);
  });

  it("scales the returns and the falls with the same risk, and names the scale", () => {
    render(<EquityCurve script="s1" equitySeries={series} />);
    fireEvent.click(button("Same risk"));
    const [account, alpha, beta] = chart(0);
    expect(account.y).toEqual([1000, 1020, 1000]);
    expect([alpha.name, beta.name]).toEqual(["Alpha ×2.0", "Beta ×0.5"]);
    for (const { y } of [alpha, beta]) [1000, 1020, 999.6].forEach((v, i) => expect(y[i]).toBeCloseTo(v));
    expect(chart(1)[1].y[2]).toBeCloseTo(-2);
  });

  it("remembers the view for the next chart", () => {
    const { unmount } = render(<EquityCurve script="s1" equitySeries={series} />);
    fireEvent.click(button("Same risk"));
    unmount();
    render(<EquityCurve script="s2" equitySeries={series} />);
    expect(chart(0)[1].name).toBe("Alpha ×2.0");
    expect(JSON.parse(localStorage.getItem("photondesk-settings")!).state.strategyLines).toBe("risk");
  });

  it("draws the account thicker and above its strategies", () => {
    render(<EquityCurve script="s1" equitySeries={series} />);
    const lines = chart(0) as unknown as { line: { width: number }; zorder?: number }[];
    expect(lines[0].line.width).toBeGreaterThan(lines[1].line.width);
    expect(lines.map((t) => t.zorder)).toEqual([1, undefined, undefined]);
  });

  it("offers nothing to a run of one strategy", () => {
    useSettingsStore.setState({ strategyLines: "risk" });
    render(<EquityCurve script="s1" equitySeries={{ dates: series.dates, curves: { Combined: [1000, 1020, 1000], "Strategy: Alpha [alloc]": [100, 110, 100] } }} />);
    expect(screen.queryByRole("radio", { name: "Same risk" })).toBeNull();
    expect(chart(0)[1].y).toEqual([100, 110, 100]);
  });
});
