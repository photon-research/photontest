// frontend/src/components/live/__tests__/PositionTable.test.tsx

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, render, screen } from "@testing-library/react";
import PositionTable from "../PositionTable";

vi.mock("@/api/live", () => ({
  getDeploymentLedger: vi.fn(),
}));

import * as api from "@/api/live";

const MOCK_ENTRIES = [
  {
    entry_id: "e1",
    symbol: "AAPL",
    side: "buy",
    quantity: 100,
    price: 150.0,
    fees: 1.5,
    strategy_name: "momentum",
    filled_at: "2026-01-01T10:00:00",
    intent_key: "ik1",
  },
];

describe("PositionTable", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => vi.useRealTimers());

  it("refreshes the recent ledger on its polling interval", async () => {
    vi.useFakeTimers();
    (api.getDeploymentLedger as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<PositionTable deploymentId="dep1" pollIntervalMs={1000} />);
    await act(async () => { await Promise.resolve(); });
    expect(api.getDeploymentLedger).toHaveBeenCalledTimes(1);
    await act(async () => { vi.advanceTimersByTime(1000); await Promise.resolve(); });
    expect(api.getDeploymentLedger).toHaveBeenCalledTimes(2);
  });

  it("shows empty state when no trades", async () => {
    (api.getDeploymentLedger as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<PositionTable deploymentId="dep1" />);
    expect(await screen.findByText("No recent trades")).toBeTruthy();
  });

  it("renders ledger entries", async () => {
    (api.getDeploymentLedger as ReturnType<typeof vi.fn>).mockResolvedValue(MOCK_ENTRIES);
    render(<PositionTable deploymentId="dep1" />);
    expect(await screen.findByText("AAPL")).toBeTruthy();
    expect(screen.getByText("buy")).toBeTruthy();
    expect(screen.getByText("150")).toBeTruthy();
    expect(screen.getByText("momentum")).toBeTruthy();
  });

  it("calls getDeploymentLedger with correct deploymentId", () => {
    (api.getDeploymentLedger as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<PositionTable deploymentId="dep1" />);
    expect(api.getDeploymentLedger).toHaveBeenCalledWith("dep1", 20);
  });

  it("shows error message when fetch fails", async () => {
    (api.getDeploymentLedger as ReturnType<typeof vi.fn>).mockRejectedValue(
      new Error("Timeout"),
    );
    render(<PositionTable deploymentId="dep1" />);
    expect(await screen.findByText(/Error loading trades: Timeout/)).toBeTruthy();
  });
});
