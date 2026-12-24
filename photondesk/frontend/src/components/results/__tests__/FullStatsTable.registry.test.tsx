// FullStatsTable and the key numbers take labels, groups, order, descriptions and
// number formats from the engine metric registry once it has loaded.
import { describe, it, expect, vi } from "vitest";
import { render, screen, waitFor } from "@testing-library/react";
import type { MetricRegistry } from "@/types/compare";

const REGISTRY: MetricRegistry = {
  groups: ["Return", "Risk", "Exposure", "Trade"],
  metrics: [
    { key: "ROR", label: "ROR", group: "Return", unit: "fraction", good_direction: "higher", description: "Engine ROR text.", order: 0 },
    { key: "Sharpe", label: "Sharpe (engine)", group: "Risk", unit: "ratio", good_direction: "higher", description: "Engine Sharpe text.", order: 1 },
    { key: "MaxDD", label: "MaxDD", group: "Risk", unit: "pct", good_direction: "lower", description: "Engine MaxDD text.", order: 2 },
    { key: "Sortino", label: "Sortino (engine)", group: "Risk", unit: "ratio", good_direction: "higher", description: "Engine Sortino text.", order: 2 },
    { key: "AvgExposure", label: "AvgExp", group: "Exposure", unit: "pct", good_direction: "neutral", description: "", order: 3 },
    { key: "PctWins", label: "Winners", group: "Trade", unit: "fraction", good_direction: "higher", description: "", order: 4 },
    { key: "WinLen", label: "WinLen", group: "Trade", unit: "count", good_direction: "neutral", description: "", order: 5 },
  ],
};

vi.mock("@/api/compare", () => ({ getMetricRegistry: vi.fn(() => Promise.resolve(REGISTRY)) }));

import FullStatsTable from "../FullStatsTable";
import StatCards from "../StatCards";

const METRICS = { ROR: 0.0544, Sharpe: 0.6684, MaxDD: 10.695, AvgExposure: 38.72, PctWins: 0.40625, Sortino: 0.9, WinLen: 3, RecoveryFactor: 2.5 };

describe("metric registry labels (engine terminology)", () => {
  it("FullStatsTable groups, orders, labels and formats rows from the registry", async () => {
    const { container } = render(<FullStatsTable metrics={METRICS} />);
    await waitFor(() => expect(screen.getByText("Sortino (engine)")).toBeTruthy());
    const groups = [...container.querySelectorAll("[data-group]")].map((g) => g.getAttribute("data-group"));
    expect(groups).toEqual(["Return", "Risk", "Exposure", "Trade"]);
    const risk = [...container.querySelectorAll("[data-group='Risk'] [data-metric]")].map((r) => r.getAttribute("data-metric"));
    // Registry metrics first, then fallback-only metrics in their fallback group.
    expect(risk).toEqual(["Sortino", "RecoveryFactor"]);
    expect(container.querySelector("[data-metric='Sortino']")?.getAttribute("title")).toContain("Engine Sortino text.");
    expect(container.querySelector("[data-metric='WinLen'] td:nth-child(2)")?.textContent).toBe("3.0");
    expect(container.querySelector("[data-metric='AvgExposure'] td:nth-child(1)")?.textContent).toBe("AvgExp");
  });

  it("StatCards takes formats and descriptions from the registry", async () => {
    const { container } = render(
      <StatCards metrics={METRICS} baseline={{ metrics: { ...METRICS, PctWins: 0.39625 }, caption: "vs 1h ago" }} />,
    );
    await waitFor(() =>
      expect(container.querySelector("[data-kpi='MaxDD']")?.getAttribute("title")).toContain("Engine MaxDD text."),
    );
    const wins = container.querySelector("[data-kpi='PctWins']");
    expect(wins?.textContent).toContain("40.6%");
    expect(wins?.querySelector("[data-kpi-delta]")?.textContent).toBe("+1.0%");
  });
});
