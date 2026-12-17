import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import RunLogConsole from "../RunLogConsole";
import type { RunLogEntry } from "@/types/run";

const LOGS: RunLogEntry[] = [
  { ts: 1711929721000, type: "progress", level: "info", message: "Loading data..." },
  { ts: 1711929722000, type: "log", level: "warning", message: "Missing bars for AAPL" },
  { ts: 1711929723000, type: "log", level: "info", message: "Backtest complete" },
];

describe("RunLogConsole", () => {
  it("renders nothing when logs are empty", () => {
    const { container } = render(<RunLogConsole logs={[]} />);
    expect(container.children.length).toBe(0);
  });

  it("renders log messages", () => {
    render(<RunLogConsole logs={LOGS} />);
    expect(screen.getByText("Loading data...")).toBeTruthy();
    expect(screen.getByText("Missing bars for AAPL")).toBeTruthy();
    expect(screen.getByText("Backtest complete")).toBeTruthy();
  });

  it("shows warning prefix", () => {
    render(<RunLogConsole logs={LOGS} />);
    // L6: the level marker is now a lucide icon labelled by its level.
    const warningLine = screen.getByText("Missing bars for AAPL").closest("div");
    expect(warningLine?.querySelector('[aria-label="warning"]')).toBeTruthy();
  });

  it("renders traceback as preformatted block", () => {
    const errorLogs: RunLogEntry[] = [
      { ts: 1000, type: "error", level: "error", message: "Traceback (most recent call last):\n  File test.py\nValueError: bad" },
    ];
    render(<RunLogConsole logs={errorLogs} />);
    expect(screen.getByText(/Traceback/)).toBeTruthy();
    const pre = document.querySelector("pre");
    expect(pre).toBeTruthy();
  });

  it("shows a truncation indicator when truncated (L10)", () => {
    render(<RunLogConsole logs={LOGS} truncated />);
    expect(screen.getByText(/truncated/i)).toBeTruthy();
  });

  it("does not show the truncation indicator by default (L10)", () => {
    render(<RunLogConsole logs={LOGS} />);
    expect(screen.queryByText(/truncated/i)).toBeNull();
  });

  // FF6(c): internal framework warnings (e.g. "ws_handler" plumbing noise) are
  // not actionable for the user and are filtered out of the console.
  it("filters internal framework warnings (ws_handler) from the console", () => {
    const noisy: RunLogEntry[] = [
      { ts: 1000, type: "log", level: "warning", message: "ws_handler: connection closed" },
      { ts: 2000, type: "log", level: "warning", message: "Missing bars for AAPL" },
    ];
    render(<RunLogConsole logs={noisy} />);
    expect(screen.queryByText(/ws_handler/)).toBeNull();
    // Genuine user-facing warnings are still shown.
    expect(screen.getByText("Missing bars for AAPL")).toBeTruthy();
  });

  it("renders nothing when only internal framework warnings remain after filtering", () => {
    const noisyOnly: RunLogEntry[] = [
      { ts: 1000, type: "log", level: "warning", message: "ws_handler: connection closed" },
    ];
    const { container } = render(<RunLogConsole logs={noisyOnly} />);
    expect(container.children.length).toBe(0);
  });
});

describe("RunLogConsole local paths", () => {
  it("shows file names instead of local folder paths, with the full line on hover", async () => {
    const { shortenLocalPaths } = await import("../RunLogConsole");
    expect(shortenLocalPaths("Loading Parquet: /demo/project/data/a1.parquet")).toBe("Loading Parquet: a1.parquet");
    expect(shortenLocalPaths("Loading CSV: C:\\Users\\me\\data\\spy.csv done")).toBe("Loading CSV: spy.csv done");
    expect(shortenLocalPaths("see https://example.com/docs/page and 1/2 of bars")).toBe("see https://example.com/docs/page and 1/2 of bars");
    expect(shortenLocalPaths("Period: 2006-01-01 to 2025-10-03")).toBe("Period: 2006-01-01 to 2025-10-03");
  });
});
