import { describe, it, expect, vi } from "vitest";
import { render, screen, within, fireEvent } from "@testing-library/react";
import SweepResults from "../SweepResults";
import { ANALYSIS } from "./fixtures";

const WRITTEN = { "data.fast@10:17": 10, "data.slow@11:17": 40 };
const NAMES = ["data.fast@10:17", "data.slow@11:17"];

const tile = (key: string) => document.querySelector(`[data-tile='${key}'] .font-mono`)?.textContent;

describe("SweepResults", () => {
  it("shows the tiles, with the written variant as 'as written'", () => {
    render(<SweepResults analysis={ANALYSIS} written={WRITTEN} names={NAMES} mode="random" fallback={null} />);
    expect(tile("variants")).toBe("3 + 1 failed");
    expect(tile("profitable")).toBe("67%");
    expect(tile("cagr-written")).toBe("18.0%");
    expect(tile("cagr-median")).toBe("12.0%");
    expect(tile("cagr-worst5")).toBe("-2.4%");
    expect(tile("worst-dd")).toBe("25.0%");
    expect(tile("trials")).toBe("17");
  });

  it("uses the open run when the sweep did not run the written numbers", () => {
    render(<SweepResults analysis={ANALYSIS} written={{ ...WRITTEN, "data.fast@10:17": 13 }} names={NAMES} mode="random"
      fallback={{ label: "run #3", metrics: { CAGR: 0.2 }, equity: null }} />);
    expect(tile("cagr-written")).toBe("20.0%");
  });

  it("draws the curves, spread, scatter and fan with the written value marked, and lists every variant", () => {
    const onOpenRun = vi.fn();
    render(<SweepResults analysis={ANALYSIS} written={WRITTEN} names={NAMES} mode="random" fallback={null} onOpenRun={onOpenRun} />);
    const charts = screen.getAllByTestId("plotly-chart");
    // Curves (fast only: slow has no points), distribution, scatter, fan.
    expect(charts).toHaveLength(4);
    const curves = JSON.parse(charts[0].getAttribute("data-traces")!);
    expect(curves).toHaveLength(1);
    expect(curves[0].x).toEqual([-10, 0]);
    expect(JSON.parse(charts[0].getAttribute("data-shapes")!)[0].x0).toBe(0);
    const spread = JSON.parse(charts[1].getAttribute("data-shapes")!);
    expect(spread.map((s: { x0: number }) => s.x0)).toEqual([0.12, 0.18]);
    const fan = JSON.parse(charts[3].getAttribute("data-traces")!);
    expect(fan.map((t: { name?: string }) => t.name).filter(Boolean)).toEqual(["5–95 %", "25–75 %", "Median", "As written"]);
    const table = screen.getByRole("grid", { name: "Sweep variants" });
    expect(within(table).getAllByRole("row").length).toBeGreaterThanOrEqual(5);
    expect(within(table).getByText("failed")).toBeTruthy();
    fireEvent.doubleClick(within(table).getByText("18.0%"));
    expect(onOpenRun).toHaveBeenCalledWith("rv2");
  });

  it("draws a heat map for two numbers on a grid and no fan", () => {
    const grid = [9, 10, 11].flatMap((x) => [36, 40].map((y) => ({ x, y, variant_id: `${x}-${y}`, metrics: { CAGR: x / 100 + y / 1000 } })));
    render(<SweepResults analysis={{ ...ANALYSIS, grid, equity_fan: { dates: [], percentiles: {} } }} written={WRITTEN} names={NAMES} mode="pct" fallback={null} />);
    const traces = screen.getAllByTestId("plotly-chart").map((c) => JSON.parse(c.getAttribute("data-traces")!));
    const heat = traces.find((t) => t[0]?.type === "heatmap");
    expect(heat[0].z).toHaveLength(2);
    expect(heat[0].z[0]).toHaveLength(3);
    expect(heat[1].name).toBe("As written");
    expect([heat[1].x, heat[1].y]).toEqual([[1], [1]]);
    expect(screen.getByText("The equity fan is drawn for random sweeps.")).toBeTruthy();
  });

  it("keeps the heat map in number order and marks written values that were not tried between their neighbours", () => {
    const grid = [240, 160, 196, 204].flatMap((x) => [12, 8].map((y) => ({ x, y, variant_id: `${x}-${y}`, metrics: { CAGR: x + y / 100 } })));
    render(<SweepResults analysis={{ ...ANALYSIS, grid }} written={{ "data.fast@10:17": 200, "data.slow@11:17": 10 }} names={NAMES} mode="pct" fallback={null} />);
    const traces = screen.getAllByTestId("plotly-chart").map((c) => JSON.parse(c.getAttribute("data-traces")!));
    const heat = traces.find((t) => t[0]?.type === "heatmap");
    expect(heat[0].z[0]).toEqual([160.08, 196.08, 204.08, 240.08]);
    expect(heat[0].customdata[1][0]).toEqual([160, 12]);
    expect([heat[1].x, heat[1].y]).toEqual([[1.5], [0.5]]);
  });
});
