import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const patchRunLabel = vi.fn();
vi.mock("@/api/compare", () => ({ patchRunLabel: (...args: unknown[]) => patchRunLabel(...args) }));
import RunHeader from "../RunHeader";
import { useRunHistoryStore } from "@/stores/runHistoryStore";
import type { RunResult } from "@/types/run";

const RUN: RunResult = {
  id: "r2",
  session_id: "s1",
  run_number: 2,
  status: "completed",
  error_message: null,
  metrics: { "Initial Capital": 100000, "Final Equity": 112345.6, Sharpe: 1.2 },
  equity_series: { dates: ["2025-01-04", "2025-01-05", "2025-01-06"], curves: { Combined: [1, 2, 3] } },
  trades: [],
  duration_ms: 3240,
  created_at: "2026-11-14T00:00:00Z",
  logs: [],
  kind: "rts_test",
  rts: {
    kind: "rts_test",
    tables: {},
    files: [],
    warnings: [],
    data_used: {
      source: "/data/crypto/funded.csv",
      origin: "script",
      rows: 960,
      symbols: 2,
      first_bar: "2025-01-04 00:00:00",
      last_bar: "2025-01-23 23:00:00",
    },
    funding: -139.79,
  },
};

const BASE: RunResult = { ...RUN, id: "r1", run_number: 1, label: null, created_at: new Date(Date.now() - 12 * 3600_000).toISOString() };

// Details open, as a browser that left it open remembers it.
beforeEach(() => { patchRunLabel.mockReset(); localStorage.setItem("photondesk:run-details", "1"); });

const props = { sessionName: "trend.rts", isBaseline: false, onPin: vi.fn() };

describe("RunHeader", () => {
  it("Details names the script, symbols, bars, seconds, data and funding", () => {
    render(<RunHeader run={RUN} baseline={null} {...props} />);
    expect(screen.getByRole("button", { name: /trend\.rts/ })).toBeTruthy();
    expect(screen.getByText("2 symbols")).toBeTruthy();
    expect(screen.getByText("3 bars")).toBeTruthy();
    expect(screen.getByText("3.2 s")).toBeTruthy();
    const data = screen.getByTestId("run-header-data");
    expect(data.textContent).toBe("Data: funded.csv (960 rows, 2025-01-04 to 2025-01-23 23:00)");
    expect(data.getAttribute("title")).toBe("/data/crypto/funded.csv");
    expect(screen.getByTestId("run-header-funding").textContent).toContain("-139.79 paid");
    expect(screen.queryByTestId("run-header-default-data")).toBeNull();
  });

  it("warns when the default dataset stood in for a missing Import", () => {
    const run = { ...RUN, rts: { ...RUN.rts!, data_used: { ...RUN.rts!.data_used!, origin: "default (default_data setting)" } } };
    render(<RunHeader run={run} baseline={null} {...props} />);
    expect(screen.getByTestId("run-header-default-data").textContent).toBe(
      "This script has no Import, so it ran on the default dataset funded.csv (from the default_data setting).",
    );
  });

  it("Details names a file that was read in place of the one the script names", () => {
    const { rerender } = render(<RunHeader run={RUN} baseline={null} {...props} />);
    expect(screen.queryByTestId("run-header-replaced")).toBeNull();
    rerender(<RunHeader run={{ ...RUN, rts: { ...RUN.rts!, bindings: { "Z:\\prices.csv": "/data/funded.csv" } } }} baseline={null} {...props} />);
    expect(screen.getByTestId("run-header-replaced").textContent).toBe("The script names Z:\\prices.csv, read from /data/funded.csv");
  });

  it("names the env or --data origin as is", () => {
    const run = { ...RUN, rts: { ...RUN.rts!, data_used: { ...RUN.rts!.data_used!, origin: "default (--data)" } } };
    render(<RunHeader run={run} baseline={null} {...props} />);
    expect(screen.getByTestId("run-header-default-data").textContent).toContain("(from --data)");
  });

  it("hides funding when the run charged none, and shows a plain backtest's data source", () => {
    const run: RunResult = { ...RUN, kind: null, rts: null, portfolio_config: { data_source: "demo_etf" } };
    render(<RunHeader run={run} baseline={null} {...props} />);
    expect(screen.queryByTestId("run-header-funding")).toBeNull();
    expect(screen.getByTestId("run-header-data").textContent).toBe("Data: demo_etf");
    expect(screen.queryByText(/symbols?$/)).toBeNull();
  });

  it("says what it compares with: relative time, or the baseline's label", () => {
    const { rerender } = render(<RunHeader run={RUN} baseline={{ run: BASE, pinned: true }} {...props} />);
    const compare = screen.getByTestId("run-header-compare");
    expect(compare.textContent).toBe("vs 12h ago");
    expect(compare.getAttribute("title")).toContain("run #1, the pinned baseline");
    rerender(<RunHeader run={RUN} baseline={{ run: { ...BASE, label: "before stops" }, pinned: false }} {...props} />);
    expect(screen.getByTestId("run-header-compare").textContent).toBe("vs before stops");
    expect(screen.getByTestId("run-header-compare").getAttribute("title")).toContain("previous run");
  });

  it("pins this run, or marks and unpins the baseline", () => {
    const onPin = vi.fn();
    const { rerender } = render(<RunHeader run={RUN} baseline={null} {...props} onPin={onPin} />);
    fireEvent.click(screen.getByRole("button", { name: /Pin as baseline/ }));
    expect(onPin).toHaveBeenLastCalledWith(true);
    rerender(<RunHeader run={RUN} baseline={null} {...props} isBaseline onPin={onPin} />);
    expect(screen.getByTestId("run-header-baseline").textContent).toBe("Baseline");
    fireEvent.click(screen.getByRole("button", { name: /Unpin/ }));
    expect(onPin).toHaveBeenLastCalledWith(false);
  });

  it("starts closed, counts the warnings, and remembers that it was opened", () => {
    localStorage.clear();
    const files = [{ name: "out/trades.csv", size: 2048 }];
    const run = { ...RUN, rts: { ...RUN.rts!, files, external_paths: ["/srv/out.csv"] } };
    const view = render(<RunHeader run={run} {...props} warnings={2} details={<p>the runs</p>} />);
    expect(screen.getByTestId("run-header").textContent).toBe("Run 2Details· 2 warnings");
    fireEvent.click(screen.getByTestId("run-details-toggle"));
    expect(screen.getByText("the runs")).toBeTruthy();
    expect(screen.getByRole("link", { name: /trades\.csv/ }).getAttribute("href")).toBe("/api/sessions/s1/runs/r2/files/out/trades.csv");
    expect(screen.getByTestId("rts-external-paths").textContent).toContain("/srv/out.csv");
    expect(screen.getByTestId("run-identity")).toBeTruthy();
    view.unmount();
    render(<RunHeader run={run} {...props} />);
    expect(screen.getByTestId("run-details")).toBeTruthy();
  });

  it("shows the script this run used on request", () => {
    render(<RunHeader run={RUN} {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Script of this run" }));
    expect(useRunHistoryStore.getState().viewRequest).toMatchObject({ sessionId: "s1", runId: "r2" });
  });

  it("opens the script's portfolio from its name", () => {
    const seen = vi.fn();
    window.addEventListener("photondesk:open-session", seen);
    render(<RunHeader run={RUN} baseline={null} {...props} />);
    fireEvent.click(screen.getByRole("button", { name: /trend\.rts/ }));
    window.removeEventListener("photondesk:open-session", seen);
    expect((seen.mock.calls[0][0] as CustomEvent).detail).toEqual({ sessionId: "s1", name: "trend.rts", runId: "r2" });
  });

  const typeNote = (text: string) => {
    fireEvent.click(screen.getByRole("button", { name: /Run note/ }));
    const field = screen.getByPlaceholderText("Add a note to this run...");
    fireEvent.change(field, { target: { value: text } });
    fireEvent.keyDown(field, { key: "Escape" });
  };

  it("saves the run's note and announces it, sending no label", async () => {
    patchRunLabel.mockResolvedValue({ id: "r2", label: "before stops", notes: "new note" });
    const seen = vi.fn();
    window.addEventListener("photondesk:run-notes", seen);
    render(<RunHeader run={{ ...RUN, label: "before stops", notes: "old note" }} baseline={null} {...props} />);
    expect(screen.getByText("· old note")).toBeTruthy();
    typeNote("new note");
    await waitFor(() => expect(seen).toHaveBeenCalledTimes(1));
    window.removeEventListener("photondesk:run-notes", seen);
    expect(patchRunLabel.mock.calls).toEqual([["r2", { notes: "new note" }]]);
    expect((seen.mock.calls[0][0] as CustomEvent).detail).toEqual({ runId: "r2", notes: "new note" });
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("a failed save says so, keeps the text with its own run and can be tried again", async () => {
    patchRunLabel.mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce({ id: "r2", label: null, notes: "my note" });
    const { rerender } = render(<RunHeader run={RUN} baseline={null} {...props} />);
    typeNote("my note");
    expect((await screen.findByRole("alert")).textContent).toContain("Could not save the run note");
    expect(screen.getByText("· my note")).toBeTruthy();

    rerender(<RunHeader run={BASE} baseline={null} {...props} />);
    expect(screen.queryByRole("alert")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Run note/ }));
    expect((screen.getByPlaceholderText("Add a note to this run...") as HTMLTextAreaElement).value).toBe("");

    rerender(<RunHeader run={RUN} baseline={null} {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(screen.queryByRole("alert")).toBeNull());
    expect(patchRunLabel).toHaveBeenLastCalledWith("r2", { notes: "my note" });
  });
});
