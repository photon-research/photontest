// frontend/src/components/live/__tests__/AlertsPanel.test.tsx

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";
import AlertsPanel from "../AlertsPanel";

vi.mock("@/api/live", () => ({
  listAlerts: vi.fn(),
  acknowledgeAlert: vi.fn(),
}));

import * as api from "@/api/live";

describe("AlertsPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  afterEach(() => vi.useRealTimers());

  it("refreshes alerts on its polling interval", async () => {
    vi.useFakeTimers();
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<AlertsPanel deploymentId="d1" pollIntervalMs={1000} />);
    await act(async () => { await Promise.resolve(); });
    expect(api.listAlerts).toHaveBeenCalledTimes(1);
    await act(async () => { vi.advanceTimersByTime(1000); await Promise.resolve(); });
    expect(api.listAlerts).toHaveBeenCalledTimes(2);
  });

  it("renders alerts with type and message", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([
      {
        alert_id: "a1",
        deployment_id: "d1",
        alert_type: "risk_breach",
        message: "Position too large",
        acknowledged: false,
        created_at: "2026-01-01T00:00:00",
      },
    ]);
    render(<AlertsPanel deploymentId="d1" />);
    expect(await screen.findByText("risk_breach")).toBeTruthy();
    expect(screen.getByText("Position too large")).toBeTruthy();
  });

  it("shows empty state when no alerts", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<AlertsPanel deploymentId="d1" />);
    // The component checks alerts.length === 0 synchronously on first render,
    // then updates after the promise resolves. Either way ends with empty.
    expect(await screen.findByText("No alerts")).toBeTruthy();
  });

  it("calls listAlerts with deploymentId", () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<AlertsPanel deploymentId="d1" />);
    expect(api.listAlerts).toHaveBeenCalledWith("d1");
  });

  it("calls listAlerts with undefined when no deploymentId", () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([]);
    render(<AlertsPanel />);
    expect(api.listAlerts).toHaveBeenCalledWith(undefined);
  });

  it("acknowledges an alert and removes it from the list", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([
      {
        alert_id: "a1",
        deployment_id: "d1",
        alert_type: "error",
        message: "Failed run",
        acknowledged: false,
        created_at: "2026-01-01T00:00:00",
      },
    ]);
    (api.acknowledgeAlert as ReturnType<typeof vi.fn>).mockResolvedValue({
      acknowledged: true,
    });
    render(<AlertsPanel deploymentId="d1" />);
    const dismissBtn = await screen.findByText("Dismiss");
    fireEvent.click(dismissBtn);
    await waitFor(() => {
      expect(api.acknowledgeAlert).toHaveBeenCalledWith("a1");
    });
    // After acknowledge, the alert is filtered out and empty state shows
    await waitFor(() => {
      expect(screen.getByText("No alerts")).toBeTruthy();
    });
  });

  it("shows error message when fetch fails", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockRejectedValue(
      new Error("Connection refused"),
    );
    render(<AlertsPanel deploymentId="d1" />);
    expect(await screen.findByText(/Error loading alerts: Connection refused/)).toBeTruthy();
  });

  it("renders multiple alerts", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([
      {
        alert_id: "a1",
        deployment_id: "d1",
        alert_type: "risk_breach",
        message: "Position limit hit",
        acknowledged: false,
        created_at: "2026-01-01T00:00:00",
      },
      {
        alert_id: "a2",
        deployment_id: "d1",
        alert_type: "execution_error",
        message: "Order rejected",
        acknowledged: false,
        created_at: "2026-01-01T01:00:00",
      },
    ]);
    render(<AlertsPanel deploymentId="d1" />);
    expect(await screen.findByText("risk_breach")).toBeTruthy();
    expect(screen.getByText("execution_error")).toBeTruthy();
    expect(screen.getByText("Position limit hit")).toBeTruthy();
    expect(screen.getByText("Order rejected")).toBeTruthy();
    // Two dismiss buttons
    const dismissBtns = screen.getAllByText("Dismiss");
    expect(dismissBtns).toHaveLength(2);
  });

  it("shows a readable dismissal error and keeps the alert visible", async () => {
    (api.listAlerts as ReturnType<typeof vi.fn>).mockResolvedValue([{
      alert_id: "a1", deployment_id: "d1", alert_type: "risk_breach", message: "Position too large",
      acknowledged: false, created_at: "2026-01-01T00:00:00",
    }]);
    (api.acknowledgeAlert as ReturnType<typeof vi.fn>).mockRejectedValue(new Error('400: {"detail":"dismiss refused"}'));
    render(<AlertsPanel deploymentId="d1" />);
    fireEvent.click(await screen.findByText("Dismiss"));
    expect(await screen.findByText("Could not dismiss alert: dismiss refused")).toBeTruthy();
    expect(screen.getByText("Position too large")).toBeTruthy();
  });
});
