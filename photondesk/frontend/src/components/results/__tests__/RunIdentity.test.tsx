import { describe, it, expect, vi, afterEach } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import RunIdentity from "../RunIdentity";
import type { RunResult } from "@/types/run";

const RUN: RunResult = {
  id: "0123456789abcdef", session_id: "s1", run_number: 1, status: "completed", error_message: null,
  metrics: {}, equity_series: null, trades: [], duration_ms: 1, created_at: "t", logs: [],
};
const HASH = "a1b2c3d4e5f60718";
const SCRIPT_RUN = {
  ...RUN,
  kind: "rts_test",
  rts: {
    kind: "rts_test", tables: {}, files: [], warnings: [], photontest_version: "9.9.9", core_path: "python",
    core_fallback: { requested: "rust", reason: "unsupported input" }, resolved_source_sha256: HASH,
  },
} as RunResult;

const writeText = vi.fn();
Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
afterEach(() => writeText.mockReset());

describe("RunIdentity", () => {
  it("a script run: id, version, core with its fallback reason and script hash, short on screen", () => {
    render(<RunIdentity run={SCRIPT_RUN} />);
    const line = screen.getByTestId("run-identity").textContent;
    expect(line).toContain("Run 01234567");
    expect(line).not.toContain(RUN.id);
    expect(line).toContain("PhotonTest 9.9.9");
    expect(line).toContain("Core: python · Fallback: unsupported input");
    expect(line).toContain("Script a1b2c3d4");
    expect(line).not.toContain(HASH);
  });

  it("an ordinary run: the version its receipt saved", () => {
    render(<RunIdentity run={{ ...RUN, receipt: { software: { photontest_version: "8.8.8" } } }} />);
    const line = screen.getByTestId("run-identity").textContent;
    expect(line).toContain("PhotonTest 8.8.8");
    expect(line).not.toMatch(/Core|Script/);
  });

  it("leaves out what was not saved", () => {
    render(<RunIdentity run={{ ...SCRIPT_RUN, rts: { kind: "rts_scan", tables: {}, files: [], warnings: [] } }} />);
    expect(screen.getByTestId("run-identity").textContent).toBe("Run 01234567Copy");
  });

  it("copies the full facts, and says so", async () => {
    writeText.mockResolvedValue(undefined);
    render(<RunIdentity run={SCRIPT_RUN} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    expect(await screen.findByText("Copied")).toBeTruthy();
    expect(writeText).toHaveBeenCalledWith(
      `Run: ${RUN.id}\nPhotonTest: 9.9.9\nCore: python\nFallback: unsupported input\nScript SHA-256: ${HASH}`,
    );
  });

  it("says when the browser refuses the copy", async () => {
    writeText.mockRejectedValue(new Error("denied"));
    render(<RunIdentity run={RUN} />);
    fireEvent.click(screen.getByRole("button", { name: "Copy" }));
    expect(await screen.findByText("Could not copy")).toBeTruthy();
  });
});
