import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";

import { useLiveStore } from "@/stores/liveStore";
import type { DeploymentDetail } from "@/types/live";

import DeploymentFormDialog from "../DeploymentFormDialog";

const mockOnClose = vi.fn();

const sampleDeployment: DeploymentDetail = {
  deployment_id: "abc123",
  name: "Crypto Momentum",
  portfolio_ref: "momentum_v2",
  broker_ref: "alpaca",
  account_ref: "paper-main",
  mode: "paper",
  state: "active",
  schedule_rule: "daily_9am",
  tags: [],
  last_run_at: null,
  last_run_status: null,
  created_at: "2026-01-01T00:00:00Z",
  updated_at: "2026-01-01T00:00:00Z",
  execution_policy: {},
  risk_policy: {},
  portfolio_options: { allow_fill_driven_exits: true },
  notes: "Test deployment",
};

beforeEach(() => {
  mockOnClose.mockClear();
  useLiveStore.setState({
    status: null,
    deployments: [],
    selectedDeploymentId: null,
    loading: false,
    error: null,
  });
});

describe("DeploymentFormDialog", () => {
  it("renders the dedicated-account create contract", () => {
    render(<DeploymentFormDialog open onClose={mockOnClose} />);

    expect(screen.getByText("New dedicated-account deployment")).toBeTruthy();
    expect(screen.getByText(/exclusively owns the named broker account/i)).toBeTruthy();
    expect(screen.getByText("Create disabled")).toBeTruthy();
    expect(screen.getByLabelText("Broker ref *")).toBeTruthy();
    expect(screen.getByLabelText("Dedicated account ref *")).toBeTruthy();
  });

  it("requires name, portfolio, broker, and exact account", async () => {
    render(<DeploymentFormDialog open onClose={mockOnClose} />);
    fireEvent.click(screen.getByText("Create disabled"));

    expect(await screen.findByText(
      "Name, portfolio, broker, and dedicated account are required.",
    )).toBeTruthy();
    expect(mockOnClose).not.toHaveBeenCalled();
  });

  it("creates a disabled deployment with optional fill-driven exits", async () => {
    const createSpy = vi.fn().mockResolvedValue(undefined);
    useLiveStore.setState({ createDeployment: createSpy } as never);
    render(<DeploymentFormDialog open onClose={mockOnClose} />);

    fireEvent.change(screen.getByLabelText("Name *"), { target: { value: "My Strategy" } });
    fireEvent.change(screen.getByLabelText("Portfolio ref *"), { target: { value: "strat_ref" } });
    fireEvent.change(screen.getByLabelText("Broker ref *"), { target: { value: "bybit" } });
    fireEvent.change(screen.getByLabelText("Dedicated account ref *"), { target: { value: "demo-main" } });
    fireEvent.click(screen.getByRole("checkbox"));
    fireEvent.click(screen.getByText("Create disabled"));

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1));
    expect(createSpy).toHaveBeenCalledWith(expect.objectContaining({
      name: "My Strategy",
      portfolio_ref: "strat_ref",
      broker_ref: "bybit",
      account_ref: "demo-main",
      mode: "paper",
      portfolio_options: { allow_fill_driven_exits: true },
    }));
    expect(mockOnClose).toHaveBeenCalled();
  });

  it("locks broker and account identity while editing", async () => {
    const updateSpy = vi.fn().mockResolvedValue(undefined);
    useLiveStore.setState({ updateDeployment: updateSpy } as never);
    render(
      <DeploymentFormDialog
        open
        onClose={mockOnClose}
        deployment={sampleDeployment}
      />,
    );

    expect(screen.getByText("Edit deployment")).toBeTruthy();
    expect((screen.getByLabelText("Broker ref *") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByLabelText("Dedicated account ref *") as HTMLInputElement).disabled).toBe(true);
    expect((screen.getByRole("checkbox") as HTMLInputElement).checked).toBe(true);

    fireEvent.change(screen.getByLabelText("Name *"), { target: { value: "Updated Name" } });
    fireEvent.click(screen.getByText("Save"));

    await waitFor(() => expect(updateSpy).toHaveBeenCalledTimes(1));
    expect(updateSpy.mock.calls[0][0]).toBe("abc123");
    expect(updateSpy.mock.calls[0][1]).toEqual(expect.objectContaining({ name: "Updated Name" }));
    expect(updateSpy.mock.calls[0][1]).not.toHaveProperty("broker_ref");
    expect(updateSpy.mock.calls[0][1]).not.toHaveProperty("account_ref");
  });

  it("preserves unsaved edits when a poll supplies a new deployment object", () => {
    const view = render(<DeploymentFormDialog open onClose={mockOnClose} deployment={sampleDeployment} />);
    const name = screen.getByLabelText("Name *") as HTMLInputElement;
    fireEvent.change(name, { target: { value: "Unsaved operator edit" } });

    view.rerender(<DeploymentFormDialog open onClose={mockOnClose} deployment={{
      ...sampleDeployment,
      name: "Polled server name",
      updated_at: "2026-01-01T00:00:30Z",
    }} />);

    expect((screen.getByLabelText("Name *") as HTMLInputElement).value).toBe("Unsaved operator edit");
  });

  it("shows the daemon detail when a save fails", async () => {
    useLiveStore.setState({ updateDeployment: vi.fn().mockRejectedValue(new Error('400: {"detail":"invalid schedule"}')) } as never);
    render(<DeploymentFormDialog open onClose={mockOnClose} deployment={sampleDeployment} />);
    fireEvent.click(screen.getByText("Save"));
    expect(await screen.findByText("invalid schedule")).toBeTruthy();
  });
});
