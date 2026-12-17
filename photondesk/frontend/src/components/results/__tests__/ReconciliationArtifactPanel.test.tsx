import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const { getReconciliationArtifact, getRatchetArtifact } = vi.hoisted(() => ({
  getReconciliationArtifact: vi.fn(),
  getRatchetArtifact: vi.fn(),
}));

vi.mock("@/api/realtest", () => ({
  getReconciliationArtifact,
  getRatchetArtifact,
}));

import ReconciliationArtifactPanel from "../ReconciliationArtifactPanel";

describe("ReconciliationArtifactPanel", () => {
  it("renders stored mismatch evidence and ratchet identity", async () => {
    getReconciliationArtifact.mockResolvedValue({
      schema_version: "photontest.realtest.reconciliation.v1",
      status: "mismatched",
      case_id: "case-1",
      source: {},
      realtest_exports: {},
      photontest_artifacts: {},
      mismatch_buckets: { formula_or_runtime_mismatch: 1 },
      mismatches: [{
        bucket: "formula_or_runtime_mismatch",
        field: "total_pnl",
        realtest_value: 12,
        photontest_value: 11,
        next_action: "inspect",
      }],
    });
    getRatchetArtifact.mockResolvedValue({
      schema: "recon_ratchet_baseline/4",
      counts: { both: 9, rt_only: 1, pt_only: 2, match_rate: 0.75 },
      economics: { rt_trades: 10, pt_trades: 11, rt_total_pnl: 100, pt_total_pnl: 99 },
      inputs: [{ role: "rts_path" }],
      window: {},
      source_commit: "commit-1",
      harness_sha256: "digest-1",
    });

    render(<ReconciliationArtifactPanel />);
    fireEvent.change(screen.getByLabelText("Reconciliation artifact path"), { target: { value: "recon.json" } });
    fireEvent.change(screen.getByLabelText("Ratchet artifact path"), { target: { value: "ratchet.json" } });
    fireEvent.click(screen.getAllByRole("button", { name: "Load" })[0]);
    await waitFor(() => expect(getReconciliationArtifact).toHaveBeenCalledWith("recon.json"));
    await screen.findByText("mismatched");
    fireEvent.click(screen.getAllByRole("button", { name: "Load" })[1]);
    await waitFor(() => expect(getRatchetArtifact).toHaveBeenCalledWith("ratchet.json"));
    expect(screen.getByText("mismatched")).toBeTruthy();
    expect(screen.getAllByText("formula_or_runtime_mismatch")).toHaveLength(2);
    expect(screen.getByText("recon_ratchet_baseline/4")).toBeTruthy();
    expect(screen.getByText("commit-1")).toBeTruthy();
  });
});
