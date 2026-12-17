// frontend/src/components/live/__tests__/DeploymentList.test.tsx
import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { useLiveStore } from "@/stores/liveStore";

vi.mock("@/api/live", () => ({
  getLiveStatus: vi.fn(),
  listDeployments: vi.fn(),
}));

import DeploymentList from "../DeploymentList";

beforeEach(() => {
  useLiveStore.setState({
    status: null,
    deployments: [
      {
        deployment_id: "d1", name: "Crypto Momentum", portfolio_ref: "p",
        broker_ref: "ccxt", mode: "paper", state: "active",
        schedule_rule: "crypto_daily", tags: [],
        last_run_at: null, last_run_status: null,
        created_at: "2026-01-01", updated_at: "2026-01-01",
      },
    ],
    selectedDeploymentId: null,
    loading: false,
    error: null,
  });
});

describe("DeploymentList", () => {
  it("renders deployment names", () => {
    render(<DeploymentList />);
    expect(screen.getByText("Crypto Momentum")).toBeTruthy();
  });

  it("selects deployment on click", () => {
    render(<DeploymentList />);
    fireEvent.click(screen.getByText("Crypto Momentum"));
    expect(useLiveStore.getState().selectedDeploymentId).toBe("d1");
  });

  it("shows a real-money badge for live deployments", () => {
    useLiveStore.setState((state) => ({
      deployments: state.deployments.map((deployment) => ({
        ...deployment,
        mode: "live",
      })),
    }));

    render(<DeploymentList />);

    expect(screen.getByText("LIVE — REAL MONEY")).toBeTruthy();
  });
});
