import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import RunGuidance from "../RunGuidance";
import type { RunLogEntry } from "@/types/run";

const ZERO_MATCH_WARNING: RunLogEntry = {
  ts: 1,
  type: "log",
  level: "warning",
  message: "Entry signal matched 0 of 504 bars",
};

describe("RunGuidance", () => {
  it("renders 0-trades guidance for a completed run that produced no trades", () => {
    render(<RunGuidance kind="empty" logs={[]} />);
    expect(screen.getByText(/0 trades/i)).toBeTruthy();
    // Actionable hint about the entry condition never matching.
    expect(screen.getAllByText(/entry condition/i).length).toBeGreaterThan(0);
  });

  it("says the entry condition never matched when the persisted count is zero", () => {
    render(<RunGuidance kind="empty" logs={[]} entrySignalMatches={0} />);
    expect(screen.getByText(/entry condition never matched/i)).toBeTruthy();
  });

  it("says signals matched but orders were not filled or accepted when the count is positive", () => {
    render(<RunGuidance kind="empty" logs={[]} entrySignalMatches={3} />);
    expect(screen.getByText(/signals matched but no orders were filled or accepted/i)).toBeTruthy();
    expect(screen.queryByText(/entry condition never matched/i)).toBeNull();
  });

  it("keeps the legacy wording when the persisted count is absent", () => {
    render(<RunGuidance kind="empty" logs={[]} />);
    expect(screen.getByText(/entry condition never matched/i)).toBeTruthy();
  });

  it("surfaces engine warnings from the run logs", () => {
    render(<RunGuidance kind="empty" logs={[ZERO_MATCH_WARNING]} />);
    expect(screen.getByText(/Entry signal matched 0 of 504 bars/)).toBeTruthy();
  });

  it("renders failure guidance with the error message and a hint", () => {
    render(
      <RunGuidance
        kind="failed"
        logs={[]}
        errorMessage="Unknown indicator 'RSII'"
      />,
    );
    expect(screen.getByText(/Unknown indicator 'RSII'/)).toBeTruthy();
    // Some actionable hint accompanies the raw error.
    expect(screen.getByText(/check/i)).toBeTruthy();
  });

  it("an RTS failure shows its message as is, the run id under Details and no Probe hint", () => {
    render(<RunGuidance kind="failed" logs={[]} errorMessage="WalkForward section replay is deferred" rtsRunId="abc123" />);
    expect(screen.getByText("WalkForward section replay is deferred")).toBeTruthy();
    expect(screen.getByText("run_id=abc123")).toBeTruthy();
    expect(screen.queryByText(/Probe/)).toBeNull();
    expect(screen.queryByText(/Expression Reference/)).toBeNull();
  });

  it("references the Expression Reference and does not render a dead Probe link when unwired", () => {
    render(<RunGuidance kind="empty" logs={[]} />);
    expect(screen.getByText(/Expression Reference/i)).toBeTruthy();
    // Without an onProbe handler, mention Probe as "coming soon" — no dead link.
    expect(screen.getByText(/coming soon/i)).toBeTruthy();
    expect(screen.queryByRole("link", { name: /count entry signals/i })).toBeNull();
    expect(screen.queryByRole("button", { name: /count entry signals/i })).toBeNull();
  });

  it("renders a one-click Probe button and calls onProbe when wired (X25)", () => {
    const onProbe = vi.fn();
    render(<RunGuidance kind="empty" logs={[]} onProbe={onProbe} />);
    // No more "coming soon" placeholder once the action is wired.
    expect(screen.queryByText(/coming soon/i)).toBeNull();
    const btn = screen.getByRole("button", { name: /count entry signals/i });
    fireEvent.click(btn);
    expect(onProbe).toHaveBeenCalled();
  });

  it("disables the Probe button while probing (X25)", () => {
    render(<RunGuidance kind="empty" logs={[]} onProbe={vi.fn()} probing={true} />);
    const btn = screen.getByRole("button", { name: /counting/i });
    expect(btn).toHaveProperty("disabled", true);
  });

  it("names the data as the problem when the error is about the data source", () => {
    render(<RunGuidance kind="failed" logs={[]} errorMessage="Unknown data source: " onProbe={() => {}} />);
    expect(screen.getByTestId("run-guidance-data").textContent).toContain("could not read its data");
    expect(screen.queryByText(/unknown indicator name/)).toBeNull();
    expect(screen.queryByText("Count entry signals")).toBeNull();
  });

  it("offers Set default data when an RTS script has no data at all", () => {
    const opened = vi.fn();
    window.addEventListener("photondesk:switch-sidebar", opened);
    render(
      <RunGuidance
        kind="failed"
        logs={[]}
        rtsRunId="r1"
        errorMessage="The script names no data and no default data is set: add an Import section"
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Set default data" }));
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ mode: "settings" });
    window.removeEventListener("photondesk:switch-sidebar", opened);
  });
});
