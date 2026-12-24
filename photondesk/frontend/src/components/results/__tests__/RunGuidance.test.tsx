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
    expect(screen.getAllByText(/entry condition/i).length).toBeGreaterThan(0);
  });

  it("says that no condition was true, and the next step for a portfolio and for a script", () => {
    const onSignal = vi.fn();
    const { rerender } = render(<RunGuidance kind="empty" logs={[]} entrySignalMatches={0} onProbe={() => {}} />);
    expect(screen.getByText("No entry condition was true on any bar of the test, so nothing was bought.")).toBeTruthy();
    expect(screen.getByText(/Next: loosen one entry condition at a time, and count how often it is true/)).toBeTruthy();
    rerender(<RunGuidance kind="empty" logs={[]} entrySignalMatches={0} rtsRunId="r1" onSignal={onSignal} />);
    fireEvent.click(screen.getByRole("button", { name: "open Signal" }));
    expect(onSignal).toHaveBeenCalled();
  });

  it("says how often the conditions were true when no order was filled", () => {
    render(<RunGuidance kind="empty" logs={[]} entrySignalMatches={1300} rtsRunId="r1" />);
    expect(screen.getByText("The entry conditions were true 1,300 times, but no order was filled.")).toBeTruthy();
    expect(screen.getByText(/Trades, Refused entries/)).toBeTruthy();
  });

  it("does not guess why when an older run did not count", () => {
    render(<RunGuidance kind="empty" logs={[]} />);
    expect(screen.getByText("No position was opened.")).toBeTruthy();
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

  it("renders a one-click Probe button and calls onProbe when wired (X25)", () => {
    const onProbe = vi.fn();
    render(<RunGuidance kind="empty" logs={[]} onProbe={onProbe} />);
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
