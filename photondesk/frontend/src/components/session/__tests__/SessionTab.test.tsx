import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor, act, cleanup } from "@testing-library/react";
import type { ReactNode } from "react";
import RecordBox from "@/components/results/RecordBox";

vi.mock("../StrategyEditor", () => ({
  default: () => <div data-testid="strategy-editor" />,
  detectAdvancedFeatures: () => [],
}));
vi.mock("../RawJsonEditor", () => ({
  default: () => <div data-testid="raw-json-editor" />,
}));
vi.mock("../PtsSourceEditor", () => ({
  default: (props: { value?: string; onChange?: (value: string) => void }) => (
    <div data-testid="pts-source-editor" data-value={props.value ?? ""}>
      <button
        data-testid="edit-source-for-test"
        onClick={() => props.onChange?.(`${props.value ?? ""}\n# pending edit`)}
      >
        Edit source
      </button>
    </div>
  ),
}));
vi.mock("../RtsSourceEditor", () => ({
  default: (props: {
    value?: string; onChange?: (value: string) => void; onSave?: () => void;
    onCheckResult?: (r: { diagnostics: { code: string }[]; errors: number; warnings: number }) => void;
  }) => (
    <div data-testid="rts-source-editor" data-value={props.value ?? ""}>
      <button
        data-testid="check-no-source-for-test"
        onClick={() => props.onCheckResult?.({ diagnostics: [{ code: "data.no_source" }], errors: 1, warnings: 0 })}
      >
        Check: no source
      </button>
      <button
        data-testid="check-ok-for-test"
        onClick={() => props.onCheckResult?.({ diagnostics: [], errors: 0, warnings: 0 })}
      >
        Check: ok
      </button>
      <button
        data-testid="edit-source-for-test"
        onClick={() => props.onChange?.(`${props.value ?? ""}\n# pending edit`)}
      >
        Edit source
      </button>
      <button data-testid="save-source-for-test" onClick={() => props.onSave?.()}>Save</button>
    </div>
  ),
}));
vi.mock("@/components/live/TradeDialog", () => ({
  default: (props: { onFix: (text: string) => void; onClose: () => void }) => (
    <button data-testid="fix-for-test" onClick={() => { props.onFix("Import: Yahoo\n"); props.onClose(); }}>Fix</button>
  ),
}));
vi.mock("../EngineOptionsPopover", () => ({
  default: (props: { onChange: (key: string, value: unknown) => void }) => (
    <button data-testid="select-rust-core" onClick={() => props.onChange("core", "rust")}>Select Rust core</button>
  ),
}));
vi.mock("@/components/results/ResultsPanel", () => ({
  default: (props: { run: unknown; openTab?: { view: string }; details?: ReactNode }) => (
    <div data-testid="results-panel" data-run={JSON.stringify(props.run)} data-open-tab={props.openTab?.view ?? ""}>
      {props.details}
      <RecordBox what="include_pnl_attribution" />
      <RecordBox what="track_excursions" />
    </div>
  ),
}));
vi.mock("../RunHistoryStrip", () => ({
  default: (props: { runs: unknown[]; activeRunId: unknown }) => (
    <div
      data-testid="run-history-strip"
      data-runs={JSON.stringify(props.runs)}
      data-active={String(props.activeRunId)}
    />
  ),
}));
vi.mock("../SweepCreator", () => ({
  default: (props: { initiallyExpanded?: boolean }) => <div data-testid="sweep-creator" data-initially-expanded={String(!!props.initiallyExpanded)} />,
}));
vi.mock("../RealTestAuditPanel", () => ({
  default: () => <div data-testid="realtest-audit-panel" />,
}));

const mockGetSession = vi.fn();
const mockUpdateSession = vi.fn();
const mockUpdateSessionSource = vi.fn();
const mockRegenerateSessionSource = vi.fn();
const mockValidateSession = vi.fn();
const mockStartRun = vi.fn();
const mockListRuns = vi.fn();
const mockGetRun = vi.fn();
const mockDiffRuns = vi.fn();
const mockExportSessionCode = vi.fn();
const mockRunProgress = {
  phase: null as string | null,
  percent: 0,
  done: false,
  error: null as string | null,
  logs: [] as unknown[],
  logsTruncated: false,
};

const mockSaveSessionFile = vi.fn();
const mockGetSessionFile = vi.fn();
vi.mock("@/api/sessions", () => ({
  saveSessionFile: (...args: unknown[]) => mockSaveSessionFile(...args),
  getSessionFile: (...args: unknown[]) => mockGetSessionFile(...args),
  reloadSessionFile: vi.fn(),
  compareSessionFile: vi.fn(),
  getSession: (...args: unknown[]) => mockGetSession(...args),
  updateSession: (...args: unknown[]) => mockUpdateSession(...args),
  updateSessionSource: (...args: unknown[]) => mockUpdateSessionSource(...args),
  regenerateSessionSource: (...args: unknown[]) => mockRegenerateSessionSource(...args),
  validateSession: (...args: unknown[]) => mockValidateSession(...args),
}));
vi.mock("@/api/runs", () => ({
  startRun: (...args: unknown[]) => mockStartRun(...args),
  listRuns: (...args: unknown[]) => mockListRuns(...args),
  getRun: (...args: unknown[]) => mockGetRun(...args),
  diffRuns: (...args: unknown[]) => mockDiffRuns(...args),
  exportSessionCode: (...args: unknown[]) => mockExportSessionCode(...args),
}));
const mockGetRunSource = vi.fn();
const mockRestoreRunVersion = vi.fn();
vi.mock("@/api/runHistory", () => ({
  getRunSource: (...args: unknown[]) => mockGetRunSource(...args),
  restoreRunVersion: (...args: unknown[]) => mockRestoreRunVersion(...args),
}));
vi.mock("@/hooks/useRunProgress", () => ({
  useRunProgress: () => mockRunProgress,
}));

import SessionTab from "../SessionTab";
import { useSettingsStore } from "@/stores/settingsStore";
import { getScope, sessionScope, useCompareStore } from "@/stores/compareStore";
import { useRunHistoryStore } from "@/stores/runHistoryStore";

const sessionFixture = {
  id: "s001",
  name: "Test",
  run_count: 0,
  portfolio_config: {
    name: "Test",
    description: "",
    strategies: [],
    initial_capital: 100000,
    data_source: "demo_etf",
    start_date: "2020-01-01",
    end_date: "2024-01-01",
    benchmark_source: null,
    engine_options: {},
  },
  source_text: "Portfolio: Test\n",
  source_format: "pts",
  source_sync_status: "synced",
  source_diagnostics: [],
  source_origin: "source",
};

async function waitForReadyRunButton(): Promise<HTMLElement> {
  await waitFor(() => {
    expect(screen.getByRole("button", { name: "Run" })).toHaveProperty(
      "disabled",
      false,
    );
  });
  return screen.getByRole("button", { name: "Run" });
}

beforeEach(() => {
  vi.useRealTimers();
  vi.resetAllMocks();
  window.sessionStorage.clear();
  useSettingsStore.getState().setSourceFirst(false);
  mockRunProgress.phase = null;
  mockRunProgress.percent = 0;
  mockRunProgress.done = false;
  mockRunProgress.error = null;
  mockRunProgress.logs = [];
  mockRunProgress.logsTruncated = false;
  mockGetSession.mockResolvedValue({ ...sessionFixture });
  mockUpdateSession.mockResolvedValue({ ...sessionFixture });
  mockGetRunSource.mockRejectedValue(new Error("no source in this test"));
  mockUpdateSessionSource.mockResolvedValue({ ...sessionFixture });
  mockRegenerateSessionSource.mockResolvedValue({ ...sessionFixture });
  mockValidateSession.mockResolvedValue({ valid: true, errors: [], warnings: [] });
  mockListRuns.mockResolvedValue([]);
  mockStartRun.mockResolvedValue({
    id: "r001",
    session_id: "s001",
    run_number: 1,
    status: "pending",
    metrics: null,
    equity_series: null,
    trades: null,
    duration_ms: null,
    created_at: "2026-01-01T00:00:00Z",
    error_message: null,
  });
  mockGetRun.mockResolvedValue({
    id: "r001",
    session_id: "s001",
    run_number: 1,
    status: "completed",
    metrics: { Sharpe: 1.42 },
    equity_series: { dates: [], curves: {} },
    trades: [],
    duration_ms: 100,
    created_at: "2026-01-01T00:00:00Z",
    error_message: null,
  });
  mockDiffRuns.mockResolvedValue({
    run_a_id: "rPrev",
    run_b_id: "rNew",
    run_a_number: 1,
    run_b_number: 2,
    metrics_diff: { Sharpe: { run_a: 0.87, run_b: 1.05, delta: 0.18 } },
    config_diff: [{ key: "strategies[0].entry_setup", run_a: "x > 0", run_b: "x > 1" }],
  });
  mockExportSessionCode.mockResolvedValue({ filename: "Test.py", code: "print('ok')" });
});

describe("SessionTab", () => {
  it("renders EditorToolbar with mode toggle", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByText("Guided")).toBeTruthy();
      expect(screen.getByText("Source")).toBeTruthy();
    });
  });

  it("shows source (PTS) editor by default", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
    });
  });

  it("exposes RealTest audit surface in source mode", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByText("RealTest Audit")).toBeTruthy();
      expect(screen.getByTestId("realtest-audit-panel")).toBeTruthy();
    });
  });

  it("switches to source mode and shows PTS editor", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Source"));
    fireEvent.click(screen.getByText("Source"));
    expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
  });

  it("renders DSL source by default when entering source mode", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Source"));
    fireEvent.click(screen.getByText("Source"));
    expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
  });

  it("renders RunHistoryStrip", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByTestId("run-history-strip")).toBeTruthy();
    });
  });

  it("keeps the Plotly-heavy ResultsPanel unloaded until a run exists", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByText("No results yet")).toBeTruthy();
    });
    expect(screen.queryByTestId("results-panel")).toBeNull();
  });

  it("calls startRun when Run button clicked", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => {
      expect(mockStartRun).toHaveBeenCalledWith("s001");
    });
  });

  it("keeps Run disabled while the started run is still in progress (DFE-03)", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s001"));
    // Let the submit settle: only the in-flight run id now marks the run as busy.
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Running/ })).toHaveProperty("disabled", true);
    });
    await new Promise((r) => setTimeout(r, 50));
    expect(screen.getByRole("button", { name: /Running/ })).toHaveProperty("disabled", true);
  });

  it("does not export stale source when the latest save fails", async () => {
    mockUpdateSessionSource.mockRejectedValueOnce(new Error("save failed"));
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => expect(screen.getByTestId("edit-source-for-test")).toBeTruthy());

    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    fireEvent.click(screen.getByRole("button", { name: "Export Code" }));

    await waitFor(() => {
      expect(screen.getByText(/Failed to save the latest portfolio changes before exporting/)).toBeTruthy();
    });
    expect(mockExportSessionCode).not.toHaveBeenCalled();
  });

  it("does not run when validation rejects and permits a later valid retry", async () => {
    mockValidateSession
      .mockResolvedValueOnce({
        valid: false,
        errors: [{ message: "Portfolio is invalid" }],
        warnings: [],
      })
      .mockResolvedValueOnce({ valid: true, errors: [], warnings: [] });
    render(<SessionTab sessionId="s001" name="Test" />);

    fireEvent.click(await waitForReadyRunButton());
    expect(await screen.findByText("Portfolio is invalid")).toBeTruthy();
    expect(mockStartRun).not.toHaveBeenCalled();

    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s001"));
  });

  it("does not run when the validation request fails", async () => {
    mockValidateSession.mockRejectedValueOnce(new Error("validation unavailable"));
    render(<SessionTab sessionId="s001" name="Test" />);

    fireEvent.click(await waitForReadyRunButton());

    expect(
      await screen.findByText(
        "Could not validate the saved portfolio. Try again before running.",
      ),
    ).toBeTruthy();
    expect(mockStartRun).not.toHaveBeenCalled();
  });

  it("shows invalid source state and disables run", async () => {
    mockGetSession.mockResolvedValue({
      ...sessionFixture,
      source_sync_status: "invalid",
      source_diagnostics: [{ level: "error", message: "Missing required Portfolio section" }],
    });
    render(<SessionTab sessionId="s001" name="Broken" />);
    await waitFor(() => {
      expect(screen.getByText(/Source has errors/i)).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: "Run" })).toHaveProperty("disabled", true);
  });

  it("offers revert to last runnable when the source is invalid", async () => {
    mockGetSession.mockResolvedValue({
      ...sessionFixture,
      source_sync_status: "invalid",
      source_diagnostics: [{ level: "error", message: "Missing required Portfolio section" }],
    });
    render(<SessionTab sessionId="s001" name="Broken" />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Revert to Last Runnable/i })).toBeTruthy();
    });
  });

  it("runs when the global current-work run event targets the session", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    window.dispatchEvent(new CustomEvent("photondesk:run-session", {
      detail: { sessionId: "s001" },
    }));
    await waitFor(() => {
      expect(mockStartRun).toHaveBeenCalledWith("s001");
    });
  });

  it("flushes the latest config before validate and run", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByDisplayValue("100000")).toBeTruthy();
    });
    fireEvent.change(screen.getByDisplayValue("100000"), {
      target: { value: "150000" },
    });
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => {
      expect(mockUpdateSession).toHaveBeenCalledWith(
        "s001",
        expect.objectContaining({
          portfolio_config: expect.objectContaining({
            initial_capital: 150000,
          }),
        }),
      );
      expect(mockValidateSession).toHaveBeenCalledWith("s001");
      expect(mockStartRun).toHaveBeenCalledWith("s001");
    });
    expect(mockUpdateSession.mock.invocationCallOrder[0]).toBeLessThan(
      mockValidateSession.mock.invocationCallOrder[0],
    );
  });

  it("loads run history on mount", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(mockListRuns).toHaveBeenCalledWith("s001");
    });
  });

  it("shows ↩ Revert in guided mode when session had prior runs and config changed", async () => {
    mockGetSession.mockResolvedValue({ ...sessionFixture, run_count: 1 });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Guided"));
    fireEvent.click(screen.getByText("Guided"));
    await waitFor(() => {
      expect(screen.getByDisplayValue("100000")).toBeTruthy();
    });
    expect(screen.queryByRole("button", { name: /Revert/i })).toBeNull();
    fireEvent.change(screen.getByDisplayValue("100000"), {
      target: { value: "200000" },
    });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Revert/i })).toBeTruthy();
    });
  });

  it("does not show ↩ Revert when no prior runs", async () => {
    mockGetSession.mockResolvedValue({ ...sessionFixture, run_count: 0 });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByDisplayValue("100000")).toBeTruthy();
    });
    fireEvent.change(screen.getByDisplayValue("100000"), {
      target: { value: "200000" },
    });
    await waitFor(() => {
      expect(screen.getByDisplayValue("200000")).toBeTruthy();
    });
    expect(screen.queryByRole("button", { name: /Revert/i })).toBeNull();
  });

  it("does not show ↩ Revert in source mode after config-affecting load", async () => {
    mockGetSession.mockResolvedValue({ ...sessionFixture, run_count: 1 });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Source"));
    fireEvent.click(screen.getByText("Source"));
    expect(screen.queryByRole("button", { name: /Revert/i })).toBeNull();
  });

  it("reverts guided config to last run snapshot and saves", async () => {
    mockGetSession.mockResolvedValue({ ...sessionFixture, run_count: 1 });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Guided"));
    fireEvent.click(screen.getByText("Guided"));
    await waitFor(() => {
      expect(screen.getByDisplayValue("100000")).toBeTruthy();
    });
    fireEvent.change(screen.getByDisplayValue("100000"), {
      target: { value: "200000" },
    });
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Revert/i })).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /Revert/i }));
    expect(screen.getByDisplayValue("100000")).toBeTruthy();
    await waitFor(
      () => {
        const last = mockUpdateSession.mock.calls.at(-1);
        expect(last?.[1]).toMatchObject({
          portfolio_config: expect.objectContaining({ initial_capital: 100000 }),
        });
      },
      { timeout: 3000 },
    );
  });

  it("refreshes the final run result after async completion", async () => {
    mockListRuns
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: "r001", session_id: "s001", run_number: 1, status: "pending",
          sharpe: null, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: null,
        },
      ])
      .mockResolvedValueOnce([
        {
          id: "r001", session_id: "s001", run_number: 1, status: "completed",
          sharpe: 1.42, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 100,
        },
      ]);
    const { rerender } = render(<SessionTab sessionId="s001" name="Test" />);
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => {
      const pendingRun = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
      expect(pendingRun?.status).toBe("pending");
    });
    mockRunProgress.done = true;
    mockRunProgress.phase = "done";
    mockRunProgress.percent = 100;
    rerender(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(mockGetRun).toHaveBeenCalledWith("s001", "r001");
    });
    await waitFor(() => {
      const completedRun = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
      expect(completedRun?.status).toBe("completed");
      expect(completedRun?.metrics?.Sharpe).toBe(1.42);
    });
  });

  it("dispatches photondesk:run-completed when a UI-triggered run finishes (FF2)", async () => {
    // The edit->run loop completes locally in SessionTab; it must also fire the
    // window event so a Recent Runs panel in another tab auto-refreshes. Mirrors
    // the agentStore payload + the existing listener contract: {sessionId, runId}.
    mockListRuns
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: "r001", session_id: "s001", run_number: 1, status: "pending",
          sharpe: null, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: null,
        },
      ])
      .mockResolvedValueOnce([
        {
          id: "r001", session_id: "s001", run_number: 1, status: "completed",
          sharpe: 1.42, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 100,
        },
      ]);

    const handler = vi.fn();
    window.addEventListener("photondesk:run-completed", handler as EventListener);
    try {
      const { rerender } = render(<SessionTab sessionId="s001" name="Test" />);
      fireEvent.click(await waitForReadyRunButton());
      await waitFor(() => {
        const pendingRun = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
        expect(pendingRun?.status).toBe("pending");
      });
      // Simulate the run WS reporting completion (mirrors the async-completion test).
      mockRunProgress.done = true;
      mockRunProgress.phase = "done";
      mockRunProgress.percent = 100;
      rerender(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => expect(handler).toHaveBeenCalled());
      await waitForReadyRunButton();
    } finally {
      window.removeEventListener("photondesk:run-completed", handler as EventListener);
    }

    const detail = (handler.mock.calls[0]![0] as CustomEvent).detail;
    expect(detail.sessionId).toBe("s001");
    expect(detail.runId).toBe("r001");
  });

  it("flushes pending saves before running (source mode)", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    // In source mode by default — click Run
    fireEvent.click(await waitForReadyRunButton());
    // The run flow: saveSourceNow (flush) → saveConfigNow → validate → startRun
    await waitFor(() => {
      expect(mockUpdateSessionSource).toHaveBeenCalled();
      expect(mockUpdateSession).toHaveBeenCalled();
      expect(mockStartRun).toHaveBeenCalledWith("s001");
    });
    expect(mockUpdateSessionSource.mock.invocationCallOrder[0]).toBeLessThan(
      mockUpdateSession.mock.invocationCallOrder[0],
    );
    expect(mockUpdateSession.mock.invocationCallOrder[0]).toBeLessThan(
      mockStartRun.mock.invocationCallOrder[0],
    );
  });

  it("an emptied date is taken out of the portfolio, not left as it was", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.change(screen.getByLabelText("Start date"), { target: { value: "" } });
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled());
    const sent = JSON.parse(JSON.stringify(mockUpdateSession.mock.calls[0][1]));
    expect(sent).toMatchObject({ start_date: null, end_date: "2024-01-01", data_source: "demo_etf" });
    expect("start_date" in sent.portfolio_config).toBe(false);
  });

  // What the server makes of an edited script: one position at most.
  const edited = { ...sessionFixture, portfolio_config: { ...sessionFixture.portfolio_config, engine_options: { max_positions: 1 } } };
  const ranWith = () => mockUpdateSession.mock.calls[0][1].engine_options;

  it("Run while the automatic save is on its way runs the edit and does not wipe it", async () => {
    let answer: (session: unknown) => void = () => {};
    mockUpdateSessionSource.mockImplementation(() => new Promise((resolve) => { answer = resolve; }));
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    await waitFor(() => expect(mockUpdateSessionSource).toHaveBeenCalledTimes(1), { timeout: 2000 });
    fireEvent.click(screen.getByRole("button", { name: "Run" }));
    await act(async () => {});
    expect(mockUpdateSession).not.toHaveBeenCalled(); // it waits for that save
    await act(async () => { answer(edited); });
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled());
    expect(ranWith()).toEqual({ max_positions: 1 });
    expect(mockUpdateSessionSource).toHaveBeenCalledTimes(1);
  });

  it("Run after an automatic save that failed sends the edit again", async () => {
    mockUpdateSessionSource.mockRejectedValueOnce(new Error("offline")).mockResolvedValue(edited);
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    await waitFor(() => expect(mockUpdateSessionSource).toHaveBeenCalledTimes(1), { timeout: 2000 });
    fireEvent.click(screen.getByRole("button", { name: "Run" }));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled());
    expect(mockUpdateSessionSource).toHaveBeenCalledTimes(2);
    expect(ranWith()).toEqual({ max_positions: 1 });
  });

  it("a date changed within a second of typing keeps the typing", async () => {
    mockUpdateSessionSource.mockResolvedValue(edited);
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    for (const value of ["2021-01-0", "2021-01-02"]) fireEvent.change(screen.getByLabelText("Start date"), { target: { value } });
    expect(screen.getByLabelText("Start date")).toHaveProperty("value", "2021-01-02"); // shown at once
    await waitFor(() => expect(mockUpdateSession).toHaveBeenCalled(), { timeout: 2000 });
    expect(mockUpdateSessionSource).toHaveBeenCalledTimes(1);
    expect(mockUpdateSession).toHaveBeenCalledTimes(1);
    expect(mockUpdateSession.mock.calls[0][1]).toMatchObject({ start_date: "2021-01-02", engine_options: { max_positions: 1 } });
  });

  it("a script whose save failed is not sent over a later edit in the form", async () => {
    mockUpdateSessionSource.mockRejectedValue(new Error("offline"));
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    await waitFor(() => expect(mockUpdateSessionSource).toHaveBeenCalledTimes(1), { timeout: 2000 });
    fireEvent.change(screen.getByDisplayValue("100000"), { target: { value: "150000" } });
    await waitFor(() => expect(mockUpdateSessionSource).toHaveBeenCalledTimes(2)); // tried once more, before the edit
    fireEvent.click(await waitForReadyRunButton());
    await waitFor(() => expect(mockStartRun).toHaveBeenCalled());
    expect(mockUpdateSessionSource).toHaveBeenCalledTimes(2);
    expect(mockUpdateSession.mock.calls[0][1].portfolio_config.initial_capital).toBe(150000);
  });

  it("a script typed just before going back to the last runnable version is not sent after it", async () => {
    mockGetSession.mockResolvedValue({ ...sessionFixture, source_sync_status: "invalid", source_diagnostics: [] });
    const page = render(<SessionTab sessionId="s001" name="Test" />);
    const back = await screen.findByRole("button", { name: /Revert to Last Runnable/i });
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    fireEvent.click(back);
    await waitFor(() => expect(mockRegenerateSessionSource).toHaveBeenCalled());
    page.unmount();
    expect(mockUpdateSessionSource).not.toHaveBeenCalled();
  });

  it.each(["closing the tab", "leaving the page"])("the last second of typing is kept on %s", async (how) => {
    const keep = how === "leaving the page" ? { keepalive: true } : undefined;
    const go = () => { if (keep) window.dispatchEvent(new Event("pagehide")); else page.unmount(); };
    let page = render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    go();
    expect(mockUpdateSessionSource.mock.calls).toEqual([
      ["s001", { source_text: "Portfolio: Test\n\n# pending edit", source_format: "pts" }, keep]]);
    page.unmount();

    page = render(<SessionTab sessionId="s001" name="Test" />); // and in the guided form
    await waitForReadyRunButton();
    fireEvent.change(screen.getByDisplayValue("100000"), { target: { value: "150000" } });
    go();
    expect(mockUpdateSession.mock.calls).toEqual([
      ["s001", expect.objectContaining({ portfolio_config: expect.objectContaining({ initial_capital: 150000 }) }), keep]]);
  });

  it("a page left without an edit sends nothing", async () => {
    const page = render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    window.dispatchEvent(new Event("pagehide"));
    page.unmount();
    expect(mockUpdateSessionSource).not.toHaveBeenCalled();
    expect(mockUpdateSession).not.toHaveBeenCalled();
  });

  it("revert to last runnable calls regenerate-source for PTS", async () => {
    mockGetSession.mockResolvedValue({
      ...sessionFixture,
      source_sync_status: "invalid",
      source_diagnostics: [{ level: "error", message: "broken" }],
    });
    mockRegenerateSessionSource.mockResolvedValue({
      ...sessionFixture,
      source_text: "Portfolio: Test\n",
      source_format: "pts",
      source_sync_status: "synced",
      source_diagnostics: [],
    });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Revert to Last Runnable/i })).toBeTruthy();
    });
    fireEvent.click(screen.getByRole("button", { name: /Revert to Last Runnable/i }));
    await waitFor(() => {
      expect(mockRegenerateSessionSource).toHaveBeenCalledWith("s001");
    });
  });

  it("mode switch from source to guided flushes pending source save", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByText("Guided"));
    // Switch to guided — should trigger saveSourceNow (which is a no-op if no pending timer)
    fireEvent.click(screen.getByText("Guided"));
    await waitFor(() => {
      expect(screen.getByTestId("strategy-editor")).toBeTruthy();
    });
  });

  it("SweepCreator is NOT rendered by default", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => {
      expect(screen.getByTestId("run-history-strip")).toBeTruthy();
    });
    expect(screen.queryByTestId("sweep-creator")).toBeNull();
  });

  it("SweepCreator is rendered after clicking the Sweep toggle", async () => {
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => screen.getByRole("button", { name: /Sweep/i }));
    expect(screen.queryByTestId("sweep-creator")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Sweep/i }));
    expect(screen.getByTestId("sweep-creator")).toBeTruthy();
    expect(screen.getByTestId("sweep-creator").getAttribute("data-initially-expanded")).toBe("true");
  });

  describe("native session events", () => {
    it("reloads runs and shows the new run when a run-completed event fires", async () => {
      mockListRuns
        .mockResolvedValueOnce([]) // initial mount
        .mockResolvedValueOnce([
          { id: "rAgent", session_id: "s001", run_number: 2, status: "completed", sharpe: 2.1, error_message: null, created_at: "2026-01-02T00:00:00Z", duration_ms: 50 },
        ]);
      mockGetRun.mockResolvedValue({
        id: "rAgent", session_id: "s001", run_number: 2, status: "completed",
        metrics: { Sharpe: 2.1 }, equity_series: { dates: [], curves: {} },
        trades: [], duration_ms: 50, created_at: "2026-01-02T00:00:00Z", error_message: null,
      });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByText("No results yet"));
      window.dispatchEvent(
        new CustomEvent("photondesk:run-completed", { detail: { sessionId: "s001", runId: "rAgent" } }),
      );
      await waitFor(() => {
        expect(mockGetRun).toHaveBeenCalledWith("s001", "rAgent");
      });
      await waitFor(() => {
        const run = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
        expect(run?.id).toBe("rAgent");
        expect(run?.metrics?.Sharpe).toBe(2.1);
      });
    });

    it("selects the requested run when a scoped photondesk:select-run event fires (open-at-run)", async () => {
      // List ordering: "rWanted" is FIRST, so the on-mount auto-select (which
      // picks the LAST completed run) lands on "rDefault" — proving the
      // select-run event actively moves selection to a DIFFERENT run.
      mockListRuns.mockResolvedValue([
        { id: "rWanted", session_id: "s001", run_number: 1, status: "completed", sharpe: 2.5, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 50 },
        { id: "rDefault", session_id: "s001", run_number: 2, status: "completed", sharpe: 1.0, error_message: null, created_at: "2026-01-02T00:00:00Z", duration_ms: 40 },
      ]);
      mockGetRun.mockImplementation(async (_s: string, runId: string) => ({
        id: runId, session_id: "s001", run_number: runId === "rWanted" ? 1 : 2, status: "completed",
        metrics: { Sharpe: runId === "rWanted" ? 2.5 : 1.0 }, equity_series: { dates: [], curves: {} },
        trades: [], duration_ms: 50, created_at: "2026-01-02T00:00:00Z", error_message: null,
      }));
      render(<SessionTab sessionId="s001" name="Test" />);
      // On mount the LAST completed run ("rDefault") is auto-selected.
      await waitFor(() => {
        expect(screen.getByTestId("run-history-strip").getAttribute("data-active")).toBe("rDefault");
      });
      mockGetRun.mockClear();

      // A scoped select-run for a DIFFERENT session must be ignored.
      window.dispatchEvent(
        new CustomEvent("photondesk:select-run", { detail: { sessionId: "other", runId: "rWanted" } }),
      );

      // Scoped to THIS session: select the requested run.
      window.dispatchEvent(
        new CustomEvent("photondesk:select-run", { detail: { sessionId: "s001", runId: "rWanted" } }),
      );

      await waitFor(() => {
        expect(mockGetRun).toHaveBeenCalledWith("s001", "rWanted");
      });
      await waitFor(() => {
        const run = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
        expect(run?.id).toBe("rWanted");
      });
      await waitFor(() => {
        expect(screen.getByTestId("run-history-strip").getAttribute("data-active")).toBe("rWanted");
      });
      // The other-session event must NOT have triggered a fetch.
      expect(mockGetRun).not.toHaveBeenCalledWith("other", "rWanted");
    });

    it("keeps the latest selection's results when an earlier selection's fetch finishes last", async () => {
      mockListRuns.mockResolvedValue([
        { id: "rSlowA", session_id: "s001", run_number: 1, status: "completed", sharpe: 1.0, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 50 },
        { id: "rFastB", session_id: "s001", run_number: 2, status: "completed", sharpe: 2.0, error_message: null, created_at: "2026-01-02T00:00:00Z", duration_ms: 50 },
        { id: "rStart", session_id: "s001", run_number: 3, status: "completed", sharpe: 3.0, error_message: null, created_at: "2026-01-03T00:00:00Z", duration_ms: 50 },
      ]);
      const pending = new Map<string, (value: unknown) => void>();
      mockGetRun.mockImplementation((_s: string, runId: string) => {
        const result = {
          id: runId, session_id: "s001", run_number: 1, status: "completed",
          metrics: { Sharpe: 1 }, equity_series: { dates: [], curves: {} },
          trades: [], duration_ms: 50, created_at: "2026-01-02T00:00:00Z", error_message: null,
        };
        if (runId === "rStart") return Promise.resolve(result);
        return new Promise((resolve) => pending.set(runId, () => resolve(result)));
      });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => {
        expect(screen.getByTestId("run-history-strip").getAttribute("data-active")).toBe("rStart");
      });

      window.dispatchEvent(new CustomEvent("photondesk:select-run", { detail: { sessionId: "s001", runId: "rSlowA" } }));
      window.dispatchEvent(new CustomEvent("photondesk:select-run", { detail: { sessionId: "s001", runId: "rFastB" } }));
      await waitFor(() => expect(pending.size).toBe(2));
      await act(async () => { pending.get("rFastB")!(undefined); });
      await act(async () => { pending.get("rSlowA")!(undefined); });

      expect(screen.getByTestId("run-history-strip").getAttribute("data-active")).toBe("rFastB");
      const run = JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null");
      expect(run?.id).toBe("rFastB");
    });

    it("opens on the script's own last run, not on a part run alone or a run of a sweep", async () => {
      const run = (id: string, n: number, extra = {}) => ({
        id, session_id: "s001", run_number: n, status: "completed", sharpe: 1, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 50, ...extra });
      mockListRuns.mockResolvedValue([run("rOwn", 1), run("rPart", 2, { sweep_id: "sw1" }), run("rTrial", 3, { optimization_id: "o1" })]);
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => expect(screen.getByTestId("run-history-strip").getAttribute("data-active")).toBe("rOwn"));
    });

  });

  describe("X1 — guided default / source preserve", () => {
    it("opens config-defined (new/template) sessions in guided mode by default", async () => {
      mockGetSession.mockResolvedValue({ ...sessionFixture, source_origin: "config" });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => {
        expect(screen.getByTestId("strategy-editor")).toBeTruthy();
      });
      expect(screen.queryByTestId("pts-source-editor")).toBeNull();
    });

    it("preserves source mode for PTS-imported (source-defined) sessions", async () => {
      mockGetSession.mockResolvedValue({ ...sessionFixture, source_origin: "source" });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => {
        expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
      });
      expect(screen.queryByTestId("strategy-editor")).toBeNull();
    });

    it("honors the source-first preference for config-defined sessions", async () => {
      useSettingsStore.getState().setSourceFirst(true);
      mockGetSession.mockResolvedValue({ ...sessionFixture, source_origin: "config" });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => {
        expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
      });
    });

    it("toggles editor mode in response to a scoped command event", async () => {
      mockGetSession.mockResolvedValue({ ...sessionFixture, source_origin: "config" });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("strategy-editor"));

      act(() => {
        window.dispatchEvent(
          new CustomEvent("photondesk:toggle-editor-mode", { detail: { sessionId: "s001" } }),
        );
      });
      await waitFor(() => {
        expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
      });

      // A toggle scoped to a different session is ignored.
      act(() => {
        window.dispatchEvent(
          new CustomEvent("photondesk:toggle-editor-mode", { detail: { sessionId: "other" } }),
        );
      });
      await waitFor(() => {
        expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
      });
    });
  });

  describe("inline diff-on-rerun (X16)", () => {
    it("shows a diff vs. the previous completed run after a rerun completes", async () => {
      mockListRuns.mockResolvedValue([
        { id: "rPrev", session_id: "s001", run_number: 1, status: "completed", sharpe: 0.87, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 50, warning_count: 0 },
        { id: "rNew", session_id: "s001", run_number: 2, status: "completed", sharpe: 1.05, error_message: null, created_at: "2026-01-02T00:00:00Z", duration_ms: 60, warning_count: 0 },
      ]);
      mockGetRun.mockImplementation(async (_s: string, runId: string) => ({
        id: runId, session_id: "s001", run_number: runId === "rPrev" ? 1 : 2, status: "completed",
        metrics: { Sharpe: runId === "rPrev" ? 0.87 : 1.05 }, equity_series: { dates: [], curves: {} },
        trades: [], duration_ms: 50, created_at: "2026-01-02T00:00:00Z", error_message: null,
      }));
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("results-panel"));
      window.dispatchEvent(
        new CustomEvent("photondesk:run-completed", { detail: { sessionId: "s001", runId: "rNew" } }),
      );
      await waitFor(() => expect(mockDiffRuns).toHaveBeenCalledWith("s001", "rPrev", "rNew"));
      await waitFor(() => expect(screen.getByTestId("run-rerun-diff")).toBeTruthy());
      // The inline diff surfaces the config delta.
      expect(screen.getByText("strategies[0].entry_setup")).toBeTruthy();
    });

    it("does not show a diff when the completed run is the first run", async () => {
      mockListRuns.mockResolvedValue([
        { id: "rOnly", session_id: "s001", run_number: 1, status: "completed", sharpe: 1.0, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 50, warning_count: 0 },
      ]);
      mockGetRun.mockResolvedValue({
        id: "rOnly", session_id: "s001", run_number: 1, status: "completed",
        metrics: { Sharpe: 1.0 }, equity_series: { dates: [], curves: {} },
        trades: [], duration_ms: 50, created_at: "2026-01-01T00:00:00Z", error_message: null,
      });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("results-panel"));
      window.dispatchEvent(
        new CustomEvent("photondesk:run-completed", { detail: { sessionId: "s001", runId: "rOnly" } }),
      );
      await new Promise((r) => setTimeout(r, 0));
      expect(mockDiffRuns).not.toHaveBeenCalled();
      expect(screen.queryByTestId("run-rerun-diff")).toBeNull();
    });
  });

  describe("results focus/maximize toggle (X24)", () => {
    function editorPanelWrapper(): HTMLElement {
      const editor = screen.getByTestId("pts-source-editor");
      const wrapper = editor.closest("[style]") as HTMLElement;
      if (!wrapper) throw new Error("editor panel wrapper not found");
      return wrapper;
    }

    it("collapses the editor zone when Hide editor is clicked", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      expect(editorPanelWrapper().className).not.toBe("hidden");

      fireEvent.click(screen.getByRole("button", { name: /hide editor/i }));

      expect(editorPanelWrapper().className).toBe("hidden");
      expect(screen.getByRole("button", { name: /show editor/i })).toBeTruthy();
    });

    it("restores the editor zone when toggled back", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      fireEvent.click(screen.getByRole("button", { name: /hide editor/i }));
      expect(editorPanelWrapper().className).toBe("hidden");
      fireEvent.click(screen.getByRole("button", { name: /show editor/i }));
      expect(editorPanelWrapper().className).not.toBe("hidden");
    });

    it("persists the focus state per session", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      fireEvent.click(screen.getByRole("button", { name: /hide editor/i }));
      expect(window.sessionStorage.getItem("photondesk:editor-focus:s001")).toBe("1");
    });

    it("restores the focus state from session storage on mount", async () => {
      window.sessionStorage.setItem("photondesk:editor-focus:s001", "1");
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      expect(editorPanelWrapper().className).toBe("hidden");
      expect(screen.getByRole("button", { name: /show editor/i })).toBeTruthy();
    });

    it("keeps focus state independent across sessions", async () => {
      window.sessionStorage.setItem("photondesk:editor-focus:s001", "1");
      render(<SessionTab sessionId="s002" name="Other" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      // s002 has no persisted focus → editor not collapsed
      expect(editorPanelWrapper().className).not.toBe("hidden");
    });
  });

  describe("edit-run loop (Phase 3)", () => {
    const completed = (n: number) => ({
      id: `r${n}`, session_id: "s001", run_number: n, status: "completed",
      sharpe: 1, error_message: null, created_at: "2026-01-01T00:00:00Z", duration_ms: 10, warning_count: 0,
    });

    function editorWrapper(): HTMLElement {
      return screen.getByTestId("pts-source-editor").closest("[style]") as HTMLElement;
    }

    async function finishRunNumber(n: number, rerender: (ui: React.ReactElement) => void) {
      mockStartRun.mockResolvedValue({ ...completed(n), status: "pending", metrics: null, equity_series: null, trades: null });
      fireEvent.click(await waitForReadyRunButton());
      await waitFor(() => expect(mockStartRun).toHaveBeenCalled());
      mockRunProgress.done = true;
      mockRunProgress.phase = "done";
      rerender(<SessionTab sessionId="s001" name="Test" />);
    }

    beforeEach(() => {
      useCompareStore.setState({ scopes: {}, runColors: {} });
      useSettingsStore.setState({ loopRuns: 2 });
    });

    it("after a run stays on the Overview, keeps the editor and lists the last N versions in Runs (G3)", async () => {
      const history = [completed(1), completed(2), completed(3)];
      mockListRuns.mockResolvedValue(history);
      mockGetRun.mockImplementation(async (_s: string, id: string) => ({ ...completed(Number(id.slice(1))), metrics: {}, equity_series: null, trades: [] }));
      const { rerender } = render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("results-panel"));
      expect(editorWrapper().className).not.toBe("hidden");

      mockListRuns.mockResolvedValue([...history, completed(4)]);
      await finishRunNumber(4, rerender);

      await waitFor(() => expect(getScope(useCompareStore.getState(), sessionScope("s001")).runs.map((r) => r.runId)).toEqual(["r4", "r3", "r2"]));
      expect(getScope(useCompareStore.getState(), sessionScope("s001")).baselineRunId).toBe("r3");
      // No jump to the Runs tab and no fold: the editor stays as the user left it.
      expect(screen.getByTestId("results-panel").getAttribute("data-open-tab")).toBe("");
      expect(editorWrapper().className).not.toBe("hidden");
      expect(window.sessionStorage.getItem("photondesk:editor-focus:s001")).toBeNull();
    });

    it("Ctrl+S in a PTS script saves at once instead of opening the browser's save box", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitForReadyRunButton();
      const event = new KeyboardEvent("keydown", { key: "s", ctrlKey: true, bubbles: true, cancelable: true });
      screen.getByLabelText("Initial capital").dispatchEvent(event);
      expect(event.defaultPrevented).toBe(true);
    });

    it("the Run key also runs from a plain form field", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitForReadyRunButton();
      fireEvent.keyDown(screen.getByLabelText("Initial capital"), { key: "Enter", ctrlKey: true, shiftKey: true });
      await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s001"));
    });

    it("C jumps to Compare, but not while typing", async () => {
      mockListRuns.mockResolvedValue([completed(1)]);
      mockGetRun.mockResolvedValue({ ...completed(1), metrics: {}, equity_series: null, trades: [] });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("results-panel"));
      fireEvent.keyDown(screen.getByLabelText("Initial capital"), { key: "c" });
      expect(screen.getByTestId("results-panel").getAttribute("data-open-tab")).toBe("");
      fireEvent.keyDown(window, { key: "c" });
      expect(screen.getByTestId("results-panel").getAttribute("data-open-tab")).toBe("runs");
    });

    it("Ctrl+E folds and shows the editor", async () => {
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));
      fireEvent.keyDown(window, { key: "e", ctrlKey: true });
      expect(editorWrapper().className).toBe("hidden");
      fireEvent.keyDown(window, { key: "e", ctrlKey: true });
      expect(editorWrapper().className).not.toBe("hidden");
    });

    it("reopens a past version read-only, and goes back to the current one", async () => {
      window.sessionStorage.setItem("photondesk:editor-focus:s001", "1");
      mockGetRunSource.mockResolvedValue({
        run_id: "r1", session_id: "s001", run_number: 1, label: "ma 30",
        source_text: "Portfolio: Old version\n", source_format: "pts", source_kind: "session", portfolio_config: {},
      });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("pts-source-editor"));

      act(() => useRunHistoryStore.getState().viewSource({ sessionId: "s001", runId: "r1" }));

      await waitFor(() => expect(screen.getByTestId("viewing-version").textContent).toContain("run #1 · ma 30"));
      expect(mockGetRunSource).toHaveBeenCalledWith("r1");
      expect(screen.getByTestId("pts-source-editor").getAttribute("data-value")).toBe("Portfolio: Old version\n");
      expect(editorWrapper().className).not.toBe("hidden"); // unfolded to show it
      fireEvent.click(screen.getByRole("button", { name: "Back to current" }));
      expect(screen.queryByTestId("viewing-version")).toBeNull();
      expect(screen.getByTestId("pts-source-editor").getAttribute("data-value")).toBe("Portfolio: Test\n");
    });

    it("restores the viewed version after confirmation and reloads the portfolio", async () => {
      mockListRuns.mockResolvedValue([completed(1), completed(2)]);
      mockGetRun.mockResolvedValue({ ...completed(2), metrics: {}, equity_series: null, trades: [] });
      mockGetRunSource.mockResolvedValue({
        run_id: "r1", session_id: "s001", run_number: 1, label: null,
        source_text: "Portfolio: Old\n", source_format: "pts", source_kind: "generated", portfolio_config: {},
      });
      mockRestoreRunVersion.mockResolvedValue({ ...sessionFixture, source_text: "Portfolio: Old\n" });
      render(<SessionTab sessionId="s001" name="Test" />);
      await waitFor(() => screen.getByTestId("results-panel"));
      act(() => useRunHistoryStore.getState().viewSource({ sessionId: "s001", runId: "r1" }));
      await waitFor(() => screen.getByTestId("viewing-version"));
      expect(screen.getByTestId("viewing-version").textContent).toContain("written from the run's settings");

      mockGetSession.mockResolvedValue({ ...sessionFixture, source_text: "Portfolio: Old\n" });
      fireEvent.click(screen.getByRole("button", { name: "Restore this version" }));
      fireEvent.click(screen.getByRole("button", { name: "Restore" }));

      await waitFor(() => expect(mockRestoreRunVersion).toHaveBeenCalledWith("r1"));
      await waitFor(() => expect(screen.getByText(/Restored the version of run #1/)).toBeTruthy());
      expect(screen.queryByTestId("viewing-version")).toBeNull();
      expect(screen.getByTestId("pts-source-editor").getAttribute("data-value")).toBe("Portfolio: Old\n");
    });

    it("shows the earlier run at once when nothing changed, and can run again anyway", async () => {
      mockStartRun.mockResolvedValueOnce({ ...completed(2), metrics: { Sharpe: 1.1 }, reused: true, repeats_run_number: 2 });
      render(<SessionTab sessionId="s001" name="Test" />);
      fireEvent.click(await waitForReadyRunButton());
      const bar = await screen.findByTestId("run-reused");
      expect(bar.textContent).toContain("Nothing changed since run #2 (script, settings and data): showing it.");
      await waitFor(() => expect(JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run") ?? "null")?.id).toBe("r2"));
      expect(mockStartRun).toHaveBeenCalledWith("s001");
      fireEvent.click(screen.getByRole("button", { name: "Run again anyway" }));
      await waitFor(() => expect(mockStartRun).toHaveBeenLastCalledWith("s001", undefined, { rerun: true }));
      expect(screen.queryByTestId("run-reused")).toBeNull();
    });

    it("says so when a run repeats the last one unchanged", async () => {
      mockStartRun.mockResolvedValue({ ...completed(3), status: "pending", repeats_run_number: 2 });
      render(<SessionTab sessionId="s001" name="Test" />);
      fireEvent.click(await waitForReadyRunButton());
      await waitFor(() => expect(screen.getByText("Nothing changed since run #2: this run repeats it.")).toBeTruthy());
    });
  });
});

describe("SessionTab with an authored RTS script", () => {
  const rtsSession = {
    ...sessionFixture,
    id: "s002",
    portfolio_config: null,
    source_text: "Strategy: Hold\n\tEntrySetup: BarNum = 1\n",
    source_format: "rts",
    origin_path: "/work/scripts/hold.rts",
  };

  beforeEach(() => {
    mockGetSession.mockResolvedValue({ ...rtsSession });
    mockUpdateSessionSource.mockResolvedValue({ ...rtsSession });
  });

  it("shows the script as plain text with Test, Optimize and Orders buttons instead of Run, Scan only with its section", async () => {
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-run-test")).toBeTruthy());
    expect(screen.getByTestId("rts-run-optimize")).toBeTruthy();
    expect(screen.queryByTestId("rts-run-scan")).toBeNull();
    expect(screen.getByTestId("rts-run-orders")).toBeTruthy();
    expect(screen.getByText("/work/scripts/hold.rts")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Run" })).toBeNull();
    expect(screen.queryByText("Guided")).toBeNull();
    expect(screen.queryByText("RealTest Audit")).toBeNull();
    expect(screen.getByTestId("rts-source-editor").getAttribute("data-value")).toBe(rtsSession.source_text);
    expect(screen.getByText("Press Test (Ctrl+Enter in the editor, Ctrl+Shift+Enter anywhere) to backtest the script.")).toBeTruthy();
  });

  it("saves the script to its file, shows the save state and runs a Test when run-on-save is on", async () => {
    mockGetSessionFile.mockResolvedValue({ state: "same", disk_text: rtsSession.source_text, sha256: "disk", encoding: "cp1252", path: "/work/scripts/hold.rts" });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByText("ANSI")).toBeTruthy());
    expect(screen.getByTestId("rts-save-state").textContent).toBe("Saved");
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    expect(screen.getByTestId("rts-save-state").textContent).toBe("Unsaved");

    fireEvent.click(screen.getByTestId("rts-more"));
    fireEvent.click(screen.getByTestId("rts-run-on-save"));
    expect(window.localStorage.getItem("photondesk:rts-run-on-save")).toBe("1");
    const edited = `${rtsSession.source_text}\n# pending edit`;
    mockSaveSessionFile.mockResolvedValue({ status: "saved", session: { ...rtsSession, source_text: edited } });
    fireEvent.click(screen.getByTestId("save-source-for-test"));
    await waitFor(() => expect(mockSaveSessionFile).toHaveBeenCalledWith("s002", edited, { baseSha: "disk" }));
    await waitFor(() => expect(screen.getByTestId("rts-save-state").textContent).toBe("Saved"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_test", { engine_options: {} }));
    window.localStorage.removeItem("photondesk:rts-run-on-save");
  });

  it("Trade puts what was typed into the file first, and opens only when that worked", async () => {
    mockGetSessionFile.mockResolvedValue({ state: "same", disk_text: rtsSession.source_text, sha256: "disk", encoding: "utf-8", path: "/work/scripts/hold.rts" });
    mockListRuns.mockResolvedValue([{ id: "test", session_id: "s002", run_number: 1, status: "completed", created_at: "t", trades: 3 }]);
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-trade")).toHaveProperty("disabled", false));
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    await waitFor(() => expect(screen.getByTestId("rts-save-state").textContent).toBe("Unsaved"));
    mockSaveSessionFile.mockResolvedValueOnce({ status: "changed_on_disk", disk_text: "other" });
    fireEvent.click(screen.getByTestId("rts-trade"));
    await waitFor(() => expect(mockSaveSessionFile).toHaveBeenCalledOnce());
    await act(async () => {});
    expect(screen.queryByTestId("fix-for-test")).toBeNull();
    cleanup();
    mockSaveSessionFile.mockImplementation(async (_id: string, text: string) => ({ status: "saved", session: { ...rtsSession, source_text: text } }));
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-trade")).toHaveProperty("disabled", false));
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    fireEvent.click(screen.getByTestId("rts-trade"));
    expect(await screen.findByTestId("fix-for-test")).toBeTruthy();
    expect(mockSaveSessionFile).toHaveBeenCalledTimes(2);
  });

  it("what Trade puts right is written to the file and tested, and nothing before the file is written", async () => {
    mockGetSessionFile.mockResolvedValue({ state: "same", disk_text: rtsSession.source_text, sha256: "disk", encoding: "utf-8", path: "/work/scripts/hold.rts" });
    mockListRuns.mockResolvedValue([{ id: "test", session_id: "s002", run_number: 1, status: "completed", created_at: "t", trades: 3 }]);
    mockSaveSessionFile.mockResolvedValueOnce({ status: "changed_on_disk", disk_text: "other" });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-trade")).toHaveProperty("disabled", false));
    mockStartRun.mockClear();
    fireEvent.click(screen.getByTestId("rts-trade"));
    fireEvent.click(await screen.findByTestId("fix-for-test"));
    await waitFor(() => expect(mockSaveSessionFile).toHaveBeenCalledWith("s002", "Import: Yahoo\n", { baseSha: "disk" }));
    expect(screen.queryByTestId("fix-for-test")).toBeNull();
    await act(async () => {});
    expect(mockStartRun).not.toHaveBeenCalled(); // somebody changed the file outside: the person decides
    cleanup();
    mockSaveSessionFile.mockResolvedValue({ status: "saved", session: { ...rtsSession, source_text: "Import: Yahoo\n" } });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-trade")).toHaveProperty("disabled", false));
    fireEvent.click(screen.getByTestId("rts-trade"));
    fireEvent.click(await screen.findByTestId("fix-for-test"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_test", { engine_options: {} }));
    expect(mockUpdateSessionSource).toHaveBeenLastCalledWith("s002", { source_text: "Import: Yahoo\n", source_format: "rts" }, undefined);
  });

  it("Robustness opens its tab on the newest Test, also from another kind of run", async () => {
    const row = (id: string, n: number, trades: number | null) => ({ id, session_id: "s002", run_number: n, status: "completed", created_at: "t", trades });
    mockListRuns.mockResolvedValue([row("test", 1, 3), row("scan", 2, null)]);
    const result = (id: string) => ({ id, session_id: "s002", run_number: 1, status: "completed", kind: id === "test" ? "rts_test" : "rts_scan",
      metrics: null, equity_series: null, trades: [], duration_ms: 5, created_at: "t", error_message: null, logs: [],
      rts: { kind: id === "test" ? "rts_test" : "rts_scan", tables: {}, files: [], warnings: [] } });
    mockGetRun.mockImplementation(async (_s: string, id: string) => result(id));
    render(<SessionTab sessionId="s002" name="hold" />);
    expect(await screen.findByTestId("rts-tables-view")).toBeTruthy();
    fireEvent.click(screen.getByTestId("rts-robustness"));
    await waitFor(() => expect(screen.getByTestId("results-panel").getAttribute("data-open-tab")).toBe("robustness"));
    expect(JSON.parse(screen.getByTestId("results-panel").getAttribute("data-run")!).id).toBe("test");
  });

  it("too narrow for both, shows the results once there are some and switches with one key", async () => {
    let measure = () => {};
    vi.stubGlobal("ResizeObserver", class { constructor(cb: () => void) { measure = cb; } observe() {} disconnect() {} });
    const width = vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(900);
    mockListRuns.mockResolvedValue([{ id: "r001", session_id: "s002", run_number: 1, status: "completed", created_at: "t", trades: 0 }]);
    try {
      render(<SessionTab sessionId="s002" name="hold" />);
      const results = await screen.findByTestId("results-panel");
      act(() => measure());
      const editor = screen.getByTestId("rts-source-editor").closest("[style]") as HTMLElement;
      const shown = () => [editor.className !== "hidden", results.closest(".hidden") === null];
      expect(shown()).toEqual([false, true]);
      expect(screen.queryByRole("separator", { name: "Editor width" })).toBeNull();
      fireEvent.keyDown(window, { key: "e", ctrlKey: true });
      expect(shown()).toEqual([true, false]);
      // A new Test brings its results to the front.
      fireEvent.click(screen.getByTestId("rts-run-test"));
      await waitFor(() => expect(shown()).toEqual([false, true]));
      width.mockReturnValue(1200);
      act(() => measure());
      expect(shown()).toEqual([true, true]);
    } finally {
      width.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it("records more on the next Test only when ticked beside its view", async () => {
    mockListRuns.mockResolvedValue([{ id: "r001", session_id: "s002", run_number: 1, status: "completed", created_at: "t", trades: 0 }]);
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-record-pnl")).toBeTruthy());
    expect(screen.getByTestId("rts-record-pnl").closest("label")!.getAttribute("title")).toMatch(/slower/);
    fireEvent.click(screen.getByTestId("rts-record-pnl"));
    fireEvent.click(screen.getByTestId("rts-run-test"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_test", { include_pnl_attribution: true, engine_options: {} }));
  });

  it("shows the changed-on-disk bar when the file changed", async () => {
    mockGetSessionFile.mockResolvedValue({ state: "changed", disk_text: "theirs", encoding: "utf-8", path: "/work/scripts/hold.rts" });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-disk-bar")).toBeTruthy());
    expect(screen.getByTestId("rts-save-state").textContent).toBe("Changed on disk");
    expect(screen.getByRole("button", { name: "Keep mine" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Load theirs" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Compare" })).toBeTruthy();
  });

  it("persists only RTS engine options and sends the chosen core on the next run", async () => {
    render(<SessionTab sessionId="s002" name="hold" />);
    fireEvent.click(await screen.findByTestId("rts-more"));
    fireEvent.click(screen.getByTestId("select-rust-core"));
    await waitFor(() => expect(mockUpdateSession).toHaveBeenCalledWith("s002", { engine_options: { core: "rust" } }));
    expect(mockUpdateSession.mock.calls[0][1]).not.toHaveProperty("portfolio_config");
    fireEvent.click(screen.getByTestId("rts-run-test"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_test", { engine_options: { core: "rust" } }));
  });

  it("saves pending text as RTS, then starts the chosen operation without validating a config", async () => {
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-run-optimize")).toBeTruthy());
    fireEvent.click(screen.getByTestId("edit-source-for-test"));
    fireEvent.click(screen.getByTestId("rts-run-optimize"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_optimize", { engine_options: {} }));
    expect(mockUpdateSessionSource).toHaveBeenCalledWith("s002", {
      source_text: `${rtsSession.source_text}\n# pending edit`,
      source_format: "rts",
    }, undefined);
    expect(mockUpdateSessionSource.mock.invocationCallOrder[0]).toBeLessThan(mockStartRun.mock.invocationCallOrder[0]);
    expect(mockValidateSession).not.toHaveBeenCalled();
    expect(mockUpdateSession).not.toHaveBeenCalled();
  });

  it("shows a stored Optimize table instead of the backtest results", async () => {
    mockListRuns.mockResolvedValue([{ id: "r9", session_id: "s002", run_number: 1, status: "completed", created_at: "t" }]);
    mockGetRun.mockResolvedValue({
      id: "r9", session_id: "s002", run_number: 1, status: "completed", kind: "rts_optimize",
      metrics: {}, equity_series: null, trades: [], duration_ms: 5, created_at: "t", error_message: null, logs: [],
      rts: {
        kind: "rts_optimize",
        tables: { testlist: { columns: ["Test", "Score"], rows: [["0001", -70], ["0002", null]] } },
        files: [],
        warnings: [],
      },
    });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("rts-table-testlist")).toBeTruthy());
    expect(screen.queryByTestId("results-panel")).toBeNull();
    expect(screen.getByText("The script's own result list")).toBeTruthy();
  });

  it("a saved run note reaches the open run and the history strip without a reload", async () => {
    mockListRuns.mockResolvedValue([
      { id: "earlier", session_id: "s002", run_number: 1, status: "completed", created_at: "t", notes: "" },
      { id: "noted", session_id: "s002", run_number: 2, status: "completed", created_at: "t", notes: "", label: "before stops" },
    ]);
    mockGetRun.mockResolvedValue({
      id: "noted", session_id: "s002", run_number: 2, status: "completed", kind: "rts_test", notes: "", label: "before stops",
      metrics: {}, equity_series: null, trades: [], duration_ms: 5, created_at: "t", error_message: null, logs: [], rts: null,
    });
    render(<SessionTab sessionId="s002" name="hold" />);
    const openRun = async () => JSON.parse((await screen.findByTestId("results-panel")).getAttribute("data-run")!);
    expect(await openRun()).toMatchObject({ id: "noted", notes: "" });
    const fetched = mockListRuns.mock.calls.length + mockGetRun.mock.calls.length;
    act(() => {
      window.dispatchEvent(new CustomEvent("photondesk:run-notes", { detail: { runId: "noted", notes: "wider stops" } }));
    });
    expect(await openRun()).toMatchObject({ notes: "wider stops", label: "before stops" });
    const strip = JSON.parse(screen.getByTestId("run-history-strip").getAttribute("data-runs")!);
    expect(strip.map((r: { notes: string }) => r.notes)).toEqual(["", "wider stops"]);
    expect(strip[1].label).toBe("before stops");
    expect(mockListRuns.mock.calls.length + mockGetRun.mock.calls.length).toBe(fetched);
  });

  it("says when the shown run used another version of the script and shows that version read-only", async () => {
    mockListRuns.mockResolvedValue([{ id: "r9", session_id: "s002", run_number: 3, status: "completed", created_at: "t" }]);
    mockGetRun.mockResolvedValue({
      id: "r9", session_id: "s002", run_number: 3, status: "completed", kind: "rts_test",
      metrics: {}, equity_series: null, trades: [], duration_ms: 5, created_at: "t", error_message: null, logs: [],
    });
    mockGetRunSource.mockResolvedValue({
      run_id: "r9", session_id: "s002", run_number: 3, label: null,
      source_text: "Strategy: Old\n", source_format: "rts", source_kind: "agent", portfolio_config: null,
    });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(screen.getByTestId("run-used-other-version").textContent).toContain("Run #3 used a different version"));
    expect(mockGetRunSource).toHaveBeenCalledWith("r9");
    fireEvent.click(screen.getByRole("button", { name: "Show that version" }));
    expect(screen.getByTestId("viewing-version").textContent).toContain("run #3");
    expect(screen.getByTestId("rts-source-editor").getAttribute("data-value")).toBe("Strategy: Old\n");
    expect(screen.queryByTestId("run-used-other-version")).toBeNull();
  });

  it("shows no version bar when the run used the text in the editor", async () => {
    mockListRuns.mockResolvedValue([{ id: "r9", session_id: "s002", run_number: 3, status: "completed", created_at: "t" }]);
    mockGetRun.mockResolvedValue({
      id: "r9", session_id: "s002", run_number: 3, status: "completed", kind: "rts_test",
      metrics: {}, equity_series: null, trades: [], duration_ms: 5, created_at: "t", error_message: null, logs: [],
    });
    mockGetRunSource.mockResolvedValue({
      run_id: "r9", session_id: "s002", run_number: 3, label: null,
      source_text: rtsSession.source_text.replace(/\n/g, "\r\n"), source_format: "rts", source_kind: "session", portfolio_config: null,
    });
    render(<SessionTab sessionId="s002" name="hold" />);
    await waitFor(() => expect(mockGetRunSource).toHaveBeenCalledWith("r9"));
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.queryByTestId("run-used-other-version")).toBeNull();
  });
});

describe("SessionTab first-run gates", () => {
  it("blocks Run and highlights the data picker until a data source is set", async () => {
    mockGetSession.mockResolvedValue({
      ...sessionFixture,
      data_source: "",
      portfolio_config: { ...sessionFixture.portfolio_config, data_source: "" },
    });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitFor(() => expect(screen.getByTestId("data-source-field").getAttribute("data-needs-data")).toBe("true"));
    expect(screen.getByRole("button", { name: "Run" })).toHaveProperty("disabled", true);
    expect(screen.getByText("Pick data to run")).toBeTruthy();
    expect(mockStartRun).not.toHaveBeenCalled();
  });

  it("takes a dataset picked on the Data page only in the session in front", async () => {
    const { useSessionStore } = await import("@/stores/sessionStore");
    useSessionStore.setState({ activeSessionId: "another" });
    render(<SessionTab sessionId="s001" name="Test" />);
    await waitForReadyRunButton();
    act(() => {
      window.dispatchEvent(new CustomEvent("photondesk:set-data-source", { detail: { dataSource: "/data/x.csv" } }));
    });
    await new Promise((r) => setTimeout(r, 1200)); // past the 1 s save debounce
    expect(mockUpdateSession).not.toHaveBeenCalled();
    useSessionStore.setState({ activeSessionId: "s001" });
    act(() => {
      window.dispatchEvent(new CustomEvent("photondesk:set-data-source", { detail: { dataSource: "/data/x.csv" } }));
    });
    await waitFor(() => expect(mockUpdateSession).toHaveBeenCalledWith("s001", expect.objectContaining({ data_source: "/data/x.csv" })), { timeout: 3000 });
    useSessionStore.setState({ activeSessionId: null });
  });

  it("an RTS script with no data of its own waits for default data; one with its own source runs", async () => {
    mockGetSession.mockResolvedValue({
      ...sessionFixture, id: "s002", portfolio_config: null, source_format: "rts",
      source_text: "Strategy: Hold\n", origin_path: "/work/scripts/hold.rts",
    });
    const opened = vi.fn();
    window.addEventListener("photondesk:switch-sidebar", opened);
    render(<SessionTab sessionId="s002" name="hold" />);
    fireEvent.click(await screen.findByTestId("check-no-source-for-test"));
    expect(screen.getByTestId("rts-run-test")).toHaveProperty("disabled", true);
    fireEvent.click(screen.getByTestId("rts-needs-data"));
    expect((opened.mock.calls[0][0] as CustomEvent).detail).toEqual({ mode: "settings" });
    fireEvent.click(screen.getByTestId("check-ok-for-test"));
    expect(screen.queryByTestId("rts-needs-data")).toBeNull();
    fireEvent.click(screen.getByTestId("rts-run-test"));
    await waitFor(() => expect(mockStartRun).toHaveBeenCalledWith("s002", "rts_test", { engine_options: {} }));
    window.removeEventListener("photondesk:switch-sidebar", opened);
  });
});
