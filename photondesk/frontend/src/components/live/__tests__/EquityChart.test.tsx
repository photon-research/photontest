// frontend/src/components/live/__tests__/EquityChart.test.tsx

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, act } from "@testing-library/react";
import EquityChart from "../EquityChart";

vi.mock("react-plotly.js/factory", () => ({
  default: () => function MockPlot() { return <div data-testid="plotly-chart" />; },
}));
vi.mock("plotly.js-basic-dist-min", () => ({ default: {} }));

vi.mock("@/api/live", () => ({
  getDeploymentEquity: vi.fn(),
}));

vi.mock("@/stores/themeStore", () => ({
  useThemeStore: (selector: (s: { theme: string }) => unknown) =>
    selector({ theme: "dark" }),
}));

vi.mock("@/constants/tokens", () => ({
  tokensFor: () => ({ accent: "#6366f1", textMuted: "#64748b" }),
  buildChartLayout: (_theme: string, overrides: Record<string, unknown>) => overrides,
}));

import * as api from "@/api/live";

describe("EquityChart", () => {
  it("shows a marker for the current single equity observation", async () => {
    vi.mocked(api.getDeploymentEquity).mockResolvedValue([
      { snapshot_id: "s1", session_id: "sess1", equity: 10000, cash: null, snapshot_ts: "2026-01-01T00:00:00" },
    ]);
    render(<EquityChart deploymentId="dep1" />);
    const chart = await screen.findByTestId("plotly-chart");
    const trace = JSON.parse(chart.getAttribute("data-traces")!)[0];
    expect(trace.mode).toContain("markers");
    expect(trace.name).toBe("Account value, as reported by the broker");
    expect(trace.y).toEqual([10000]);
  });
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("shows empty state when no snapshots", async () => {
    (api.getDeploymentEquity as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<EquityChart deploymentId="dep1" />);
    expect(await screen.findByText("No equity data")).toBeTruthy();
  });

  it("shows error message when fetch fails", async () => {
    (api.getDeploymentEquity as ReturnType<typeof vi.fn>).mockRejectedValue(
      new Error("Service unavailable"),
    );
    render(<EquityChart deploymentId="dep1" />);
    expect(await screen.findByText(/Error loading equity: Service unavailable/)).toBeTruthy();
  });

  it("calls getDeploymentEquity with correct deploymentId", () => {
    (api.getDeploymentEquity as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<EquityChart deploymentId="dep1" />);
    expect(api.getDeploymentEquity).toHaveBeenCalledWith("dep1");
  });

  it("polls for updates at the given interval", async () => {
    vi.useFakeTimers();
    (api.getDeploymentEquity as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<EquityChart deploymentId="dep1" pollIntervalMs={5000} />);
    expect(api.getDeploymentEquity).toHaveBeenCalledTimes(1);
    await act(async () => {
      vi.advanceTimersByTime(5000);
    });
    expect(api.getDeploymentEquity).toHaveBeenCalledTimes(2);
    await act(async () => {
      vi.advanceTimersByTime(5000);
    });
    expect(api.getDeploymentEquity).toHaveBeenCalledTimes(3);
  });

  it("renders chart when snapshots are available", async () => {
    (api.getDeploymentEquity as ReturnType<typeof vi.fn>).mockResolvedValue([
      { snapshot_id: "s1", session_id: "sess1", equity: 10000, cash: null, snapshot_ts: "2026-01-01T00:00:00" },
      { snapshot_id: "s2", session_id: "sess1", equity: 10500, cash: null, snapshot_ts: "2026-01-02T00:00:00" },
    ]);
    render(<EquityChart deploymentId="dep1" />);
    expect(await screen.findByTestId("plotly-chart")).toBeTruthy();
  });
});
