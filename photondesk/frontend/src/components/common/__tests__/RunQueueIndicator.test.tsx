import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import RunQueueIndicator from "../RunQueueIndicator";

vi.mock("@/stores/runQueueStore", () => ({
  useRunQueueStore: vi.fn((selector) => {
    const state = {
      activeRuns: [
        { id: "r1", session_id: "s1", run_number: 1, status: "running", sharpe: null, error_message: null, created_at: "", duration_ms: null },
      ],
      startPolling: vi.fn(),
      stopPolling: vi.fn(),
    };
    return selector ? selector(state) : state;
  }),
}));

describe("RunQueueIndicator", () => {
  it("shows run count when active", () => {
    render(<RunQueueIndicator />);
    expect(screen.getByText("1")).toBeTruthy();
  });

  it("shows running label", () => {
    render(<RunQueueIndicator />);
    expect(screen.getByTitle("Active runs")).toBeTruthy();
  });
});
