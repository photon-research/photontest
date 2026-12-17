// frontend/src/components/live/__tests__/KillSwitchToggle.test.tsx
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { useLiveStore } from "@/stores/liveStore";

vi.mock("@/api/live", () => ({
  getLiveStatus: vi.fn(),
  toggleKillSwitch: vi.fn().mockResolvedValue({ active: true }),
}));

import KillSwitchToggle from "../KillSwitchToggle";

beforeEach(() => {
  useLiveStore.setState({
    status: { available: true, kill_switch_active: false, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
    deployments: [],
    selectedDeploymentId: null,
    loading: false,
    error: null,
  });
});

describe("KillSwitchToggle", () => {
  it("shows off state by default", () => {
    render(<KillSwitchToggle />);
    expect(screen.getByText("Kill Switch Off")).toBeTruthy();
  });

  it("shows confirmation when activating", () => {
    render(<KillSwitchToggle />);
    fireEvent.click(screen.getByText("Kill Switch Off"));
    expect(screen.getByText("Activate Kill Switch?")).toBeTruthy();
  });

  it("states that kill-switch control is protected by the loopback capability", () => {
    render(<KillSwitchToggle />);
    fireEvent.click(screen.getByText("Kill Switch Off"));
    expect(screen.getByText(/loopback capability-protected/)).toBeTruthy();
    expect(screen.getByText(/prevents non-dry-run order submissions/)).toBeTruthy();
  });

  it("shows active state when kill switch is on", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: true, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
      deployments: [],
      selectedDeploymentId: null,
      loading: false,
      error: null,
    });
    render(<KillSwitchToggle />);
    expect(screen.getByText("KILL SWITCH ON")).toBeTruthy();
  });

  it("asks for confirmation before deactivating too", () => {
    useLiveStore.setState({
      status: { available: true, kill_switch_active: true, deployment_count: 0, active_deployment_count: 0, alert_count: 0, daemon_url: "http://127.0.0.1:8000" },
    });
    render(<KillSwitchToggle />);
    fireEvent.click(screen.getByText("KILL SWITCH ON"));
    expect(screen.getByText("Deactivate Kill Switch?")).toBeTruthy();
  });

  it("keeps the confirmation open and disables repeat requests while pending", async () => {
    let finish!: () => void;
    useLiveStore.setState({
      toggleKillSwitch: vi.fn(() => new Promise<void>((resolve) => { finish = resolve; })),
    } as never);
    render(<KillSwitchToggle />);
    fireEvent.click(screen.getByText("Kill Switch Off"));
    const confirm = screen.getByRole("button", { name: "Activate" }) as HTMLButtonElement;
    fireEvent.click(confirm);
    expect(confirm.disabled).toBe(true);
    expect(screen.getByRole("dialog")).toBeTruthy();
    finish();
  });
});
