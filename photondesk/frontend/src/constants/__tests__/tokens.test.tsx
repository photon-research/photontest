import { describe, it, expect, beforeEach, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { tokensFor, buildChartLayout, SERIES_PALETTE } from "../tokens";
import { useThemeStore } from "@/stores/themeStore";

// Mock plotly so EquityCurve exposes its layout as serialized JSON.
vi.mock("react-plotly.js/factory", () => ({
  default: () =>
    function MockPlot(props: { layout: unknown }) {
      return <div data-testid="plot" data-layout={JSON.stringify(props.layout)} />;
    },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

describe("tokensFor", () => {
  it("returns distinct token sets per theme with proper light/dark text", () => {
    const dark = tokensFor("dark");
    const light = tokensFor("light");
    // Dark text is light-colored; light text is dark-colored (real contrast).
    expect(dark.text).toBe("#c0c0d0");
    expect(light.text).toBe("#1e293b");
    expect(dark.text).not.toBe(light.text);
  });

  it("keeps dark tokens at the previous hardcoded chart values (no dark regression)", () => {
    const dark = tokensFor("dark");
    expect(dark.textMuted).toBe("#94a3b8"); // old hardcoded font color
    expect(dark.grid).toBe("rgba(51,65,85,0.4)"); // old hardcoded gridcolor
    expect(dark.chartBg).toBe("transparent"); // old paper/plot bg
  });

  it("re-exports the shared series palette", () => {
    expect(SERIES_PALETTE.length).toBeGreaterThan(0);
    expect(SERIES_PALETTE[0]).toBe("#6366f1");
  });
});

describe("buildChartLayout (pure)", () => {
  it("uses light token colors when theme is light", () => {
    const layout = buildChartLayout("light") as Record<string, any>;
    expect(layout.font.color).toBe(tokensFor("light").textMuted); // "#475569"
    expect(layout.xaxis.gridcolor).toBe(tokensFor("light").grid);
    expect(layout.paper_bgcolor).toBe(tokensFor("light").chartBg); // "#ffffff"
  });

  it("uses dark token colors when theme is dark", () => {
    const layout = buildChartLayout("dark") as Record<string, any>;
    expect(layout.font.color).toBe("#94a3b8");
    expect(layout.xaxis.gridcolor).toBe("rgba(51,65,85,0.4)");
    expect(layout.paper_bgcolor).toBe("transparent");
  });

  it("deep-merges overrides without losing themed axis colors", () => {
    const layout = buildChartLayout("light", {
      xaxis: { range: ["2020", "2021"] },
    }) as Record<string, any>;
    expect(layout.xaxis.range).toEqual(["2020", "2021"]);
    // themed gridcolor survives the merge
    expect(layout.xaxis.gridcolor).toBe(tokensFor("light").grid);
  });
});

// Component-level: a real chart must select theme colors from the store.
import EquityCurve from "@/components/results/EquityCurve";
import type { EquitySeries } from "@/types/run";

const SERIES: EquitySeries = {
  dates: ["2020-01-02", "2020-01-03", "2020-01-06"],
  curves: { Combined: [100, 102, 101] },
};

function layoutColor() {
  const el = screen.getAllByTestId("plotly-chart")[0];
  return JSON.parse(el.getAttribute("data-layout") || "{}");
}

describe("EquityCurve theme-awareness", () => {
  beforeEach(() => useThemeStore.setState({ theme: "dark" }));

  it("renders dark-theme font color when theme is dark", () => {
    useThemeStore.setState({ theme: "dark" });
    render(<EquityCurve script="s1" equitySeries={SERIES} />);
    expect(layoutColor().font.color).toBe(tokensFor("dark").textMuted); // "#94a3b8"
  });

  it("renders light-theme font color when theme is light", () => {
    useThemeStore.setState({ theme: "light" });
    render(<EquityCurve script="s1" equitySeries={SERIES} />);
    expect(layoutColor().font.color).toBe(tokensFor("light").textMuted); // "#475569"
  });
});
