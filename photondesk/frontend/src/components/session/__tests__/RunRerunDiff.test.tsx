import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import RunRerunDiff from "../RunRerunDiff";
import type { RunDiff } from "@/api/runs";

vi.mock("@/api/runs", () => ({
  diffRuns: vi.fn(),
}));

import { diffRuns } from "@/api/runs";

const DIFF: RunDiff = {
  run_a_id: "prev",
  run_b_id: "curr",
  run_a_number: 1,
  run_b_number: 2,
  metrics_diff: {
    Sharpe: { run_a: 0.87, run_b: 1.05, delta: 0.18 },
  },
  config_diff: [{ key: "strategies[0].entry_setup", run_a: "x > 0", run_b: "x > 1" }],
};

describe("RunRerunDiff", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("fetches the diff between the previous and the current run", async () => {
    (diffRuns as ReturnType<typeof vi.fn>).mockResolvedValue(DIFF);
    render(
      <RunRerunDiff sessionId="s1" previousRunId="prev" currentRunId="curr" onClose={() => {}} />,
    );
    await waitFor(() => expect(diffRuns).toHaveBeenCalledWith("s1", "prev", "curr"));
  });

  it("renders the config delta via RunDiffView once loaded", async () => {
    (diffRuns as ReturnType<typeof vi.fn>).mockResolvedValue(DIFF);
    render(
      <RunRerunDiff sessionId="s1" previousRunId="prev" currentRunId="curr" onClose={() => {}} />,
    );
    await waitFor(() => {
      const view = screen.getByTestId("run-diff-view");
      expect(view.getAttribute("data-state")).toBe("ready");
    });
    expect(screen.getByText("strategies[0].entry_setup")).toBeTruthy();
  });

  it("shows the X26 signature key-metric headline (Sharpe 0.87 → 1.05) once loaded", async () => {
    (diffRuns as ReturnType<typeof vi.fn>).mockResolvedValue(DIFF);
    render(
      <RunRerunDiff sessionId="s1" previousRunId="prev" currentRunId="curr" onClose={() => {}} />,
    );
    const row = await screen.findByTestId("key-metric-Sharpe");
    expect(row.textContent).toContain("0.87");
    expect(row.textContent).toContain("1.05");
    expect(row.textContent).toContain("+0.18");
  });

  it("calls onClose when dismissed", async () => {
    (diffRuns as ReturnType<typeof vi.fn>).mockResolvedValue(DIFF);
    const onClose = vi.fn();
    render(
      <RunRerunDiff sessionId="s1" previousRunId="prev" currentRunId="curr" onClose={onClose} />,
    );
    fireEvent.click(screen.getByRole("button", { name: /dismiss|close/i }));
    expect(onClose).toHaveBeenCalled();
  });

  it("renders nothing useful (no diff fetch) when there is no previous run", () => {
    render(
      <RunRerunDiff sessionId="s1" previousRunId={null} currentRunId="curr" onClose={() => {}} />,
    );
    expect(diffRuns).not.toHaveBeenCalled();
    expect(screen.queryByTestId("run-rerun-diff")).toBeNull();
  });

  it("hides itself if the diff request fails", async () => {
    (diffRuns as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("boom"));
    render(
      <RunRerunDiff sessionId="s1" previousRunId="prev" currentRunId="curr" onClose={() => {}} />,
    );
    await waitFor(() => expect(diffRuns).toHaveBeenCalled());
    await waitFor(() => expect(screen.queryByTestId("run-rerun-diff")).toBeNull());
  });
});
