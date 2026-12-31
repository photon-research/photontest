import { describe, it, expect, vi, beforeEach } from "vitest";
import { act, render, screen, fireEvent, waitFor } from "@testing-library/react";

const progress = vi.hoisted(() => ({ value: { done: false, error: null as string | null, cancelled: false, percent: 0 } }));
vi.mock("@/hooks/useRunProgress", () => ({ useRunProgress: () => progress.value }));
vi.mock("@/components/layout/PhoneScriptEditor", () => ({
  default: ({ onTest }: { onTest?: (text: string) => void }) => <button type="button" onClick={() => onTest?.("Strategy: T\n")}>Test</button>,
}));
vi.mock("@/components/live/LiveDashboard", () => ({ default: () => <div data-testid="phone-live" /> }));
vi.mock("@/api/runs", () => ({
  startRun: vi.fn(async () => ({ id: "r3", session_id: "s1", run_number: 3, status: "pending" })),
  listRuns: vi.fn(async () => [
    { id: "r1", session_id: "s1", run_number: 1, status: "completed", created_at: "2026-11-01T10:00:00" },
    { id: "r2", session_id: "s1", run_number: 2, status: "completed", created_at: "2026-11-02T10:00:00" },
  ]),
  listRecentRuns: vi.fn(async () => ({
    items: [{ id: "r2", session_id: "s1", session_name: "Trend", run_number: 2, status: "completed",
      created_at: "2026-11-02T10:00:00", cagr: null, max_dd: null, trades: 4, source_kind: "agent" }],
    total: 1,
  })),
}));
vi.mock("@/api/sessions", () => ({
  getSession: vi.fn(async (id: string) => ({ id, name: "Trend", source_format: "pts", source_text: "strategy text", origin_path: null })),
  updateSessionSource: vi.fn(async () => ({})),
}));
vi.mock("@/stores/runCache", () => ({
  getRunCached: vi.fn(async (_s: string, id: string) => ({ id, session_id: "s1", run_number: 2 })),
}));
const overviewProps = vi.fn();
vi.mock("@/components/results/StatCards", () => ({ KeyStrip: () => <div data-testid="key-strip" /> }));
vi.mock("@/components/results/OverviewTab", () => ({
  default: (props: { run: { id: string } }) => { overviewProps(props); return <div>overview of {props.run.id}</div>; },
}));
vi.mock("@/components/results/ExposureChart", () => ({ default: () => <p data-testid="exposure-chart" /> }));
vi.mock("@/components/results/ReturnSpread", () => ({
  default: () => <p data-testid="return-spread" />,
}));
const getRunBenchmark = vi.hoisted(() => vi.fn());
vi.mock("@/api/compare", async (original) => ({ ...(await original<typeof import("@/api/compare")>()), getRunBenchmark }));
vi.mock("@/utils/metricRegistry", async (original) => ({ ...(await original<typeof import("@/utils/metricRegistry")>()), useMetricRegistry: () => ({}), metricMeta: () => ({ format: String }) }));

import PhoneShell from "../PhoneShell";
import * as runsApi from "@/api/runs";
import * as sessionsApi from "@/api/sessions";
import { getRunCached } from "@/stores/runCache";
import { clearBenchmarks, useBenchmarkStore } from "@/stores/benchmarkStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";

const sessions = [{ id: "s1", name: "Trend", workspace_id: 0, run_count: 2 } as never];

describe("PhoneShell", () => {
  beforeEach(() => window.history.replaceState(null, "", "/"));

  it("has Live only in a copy with the live part, and a message's link opens it", async () => {
    const show = (hasLive: boolean) => <PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} hasLive={hasLive} />;
    const plain = render(show(false));
    expect(screen.queryByRole("button", { name: "Live" })).toBeNull();
    plain.rerender(show(true));
    fireEvent.click(screen.getByRole("button", { name: "Live" }));
    expect(await screen.findByTestId("phone-live")).toBeTruthy();
    plain.unmount();
    window.history.replaceState(null, "", "/?view=live&deployment=dep1&tab=problems");
    render(show(true));
    expect(await screen.findByTestId("phone-live")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Live" }).getAttribute("aria-current")).toBe("page");
  });

  it("walks Scripts → Results (latest run) → Runs → Script with the bottom bar", async () => {
    const select = vi.fn();
    render(<PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={select} />);
    fireEvent.click(screen.getByRole("button", { name: /Trend/ }));
    expect(select).toHaveBeenCalledWith("s1");
    expect(await screen.findByText("overview of r2")).toBeTruthy();
    expect(window.location.search).toBe("?session=s1&run=r2&tab=overview");

    fireEvent.click(screen.getByTestId("phone-tab-runs"));
    expect(await screen.findByText("agent")).toBeTruthy();
    fireEvent.click(screen.getByTestId("phone-tab-script"));
    expect(await screen.findByText("strategy text")).toBeTruthy();
  });

  it("opens what an agent or a link opens", async () => {
    render(<PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={vi.fn()} />);
    window.dispatchEvent(new CustomEvent("photondesk:open-session", { detail: { sessionId: "s1", runId: "r1" } }));
    await waitFor(() => expect(screen.getByTestId("phone-tab-results").getAttribute("aria-current")).toBe("page"));
    expect(await screen.findByText("overview of r1")).toBeTruthy();
  });

  it("picks the workspace above the script list (G4)", () => {
    const change = vi.fn();
    render(
      <PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={vi.fn()}
        workspaceNames={["W1", "W2", "W3", "W4"]} activeWorkspace={0} onWorkspaceChange={change} />,
    );
    expect(screen.getByTestId("phone-tab-files").textContent).toBe("Scripts");
    fireEvent.change(screen.getByTestId("phone-workspace"), { target: { value: "2" } });
    expect(change).toHaveBeenCalledWith(2);
  });

  it("Test saves the text, starts an RTS Test and opens Results when it ends (G4)", async () => {
    vi.mocked(sessionsApi.getSession).mockResolvedValueOnce({ id: "s1", name: "Trend", source_format: "rts", source_text: "x", origin_path: null, engine_options: { core: "rust" } } as never);
    const done = vi.fn();
    window.addEventListener("photondesk:run-completed", done);
    const { rerender } = render(<PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} />);
    fireEvent.click(screen.getByTestId("phone-tab-script"));
    fireEvent.click(await screen.findByRole("button", { name: "Test" }));
    await waitFor(() => expect(runsApi.startRun).toHaveBeenCalledWith("s1", "rts_test", { engine_options: { core: "rust" } }));
    expect(sessionsApi.updateSessionSource).toHaveBeenCalledWith("s1", { source_text: "Strategy: T\n", source_format: "rts" });
    await waitFor(() => expect(screen.getByTestId("phone-tab-results").getAttribute("aria-current")).toBe("page"));
    expect(screen.getByTestId("phone-test-status").textContent).toContain("Testing");
    progress.value = { ...progress.value, done: true, percent: 100 };
    rerender(<PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} />);
    await waitFor(() => expect(done).toHaveBeenCalled());
    expect(screen.queryByTestId("phone-test-status")).toBeNull();
    window.removeEventListener("photondesk:run-completed", done);
    progress.value = { ...progress.value, done: false, percent: 0 };
  });
});

describe("PhoneShell results: period and benchmark", () => {
  const LONG = ["2022-01-03", "2023-01-03", "2023-07-03", "2024-01-02", "2024-06-03"];
  const SHORT = ["2025-01-06", "2025-01-07", "2025-01-08"];
  const makeRun = (id: string, dates: string[]) => ({
    id, session_id: "s1", run_number: 1, status: "completed", metrics: { "Initial Capital": 100, InformationRatio: 0.5 }, trades: [],
    equity_series: { dates, curves: { Combined: dates.map((_, i) => 101 + i), "Benchmark: QQQ": dates.map(() => 100) } },
  });
  const RUNS: Record<string, ReturnType<typeof makeRun>> = { r1: makeRun("r1", SHORT), r2: makeRun("r2", LONG), r9: makeRun("r9", LONG) };
  const answer = (runId: string, symbol: string, request: object | null) => ({
    run_id: runId, symbol, source: "test", equity: request ? null : RUNS[runId].equity_series.dates.map(() => 7),
    benchmark_metrics: { status: "available", benchmark_id: symbol, benchmark_label: `Benchmark: ${symbol}`, benchmark: { CAGR: request ? 0.07 : 0.08 } },
  });
  const overview = () => overviewProps.mock.lastCall![0];
  const curves = () => Object.keys(overview().run.equity_series.curves);
  const query = () => new URLSearchParams(window.location.search);
  const open = (search: string) => {
    window.history.replaceState(null, "", search);
    return render(<PhoneShell sessions={sessions} loading={false} activeSessionId={null} onSelectSession={vi.fn()} />);
  };
  const pickRun = (id: string) => fireEvent.change(screen.getByRole("combobox", { name: "Run" }), { target: { value: id } });
  const pickBenchmark = (value: string) => fireEvent.change(screen.getByRole("combobox", { name: "Benchmark" }), { target: { value } });
  const tap = (name: string) => fireEvent.click(screen.getByRole("radio", { name }));
  /** Answers that arrive when the test says so, by key. */
  function held<T>() {
    const waiting = new Map<string, (value: T) => void>();
    return {
      ask: (key: string) => new Promise<T>((resolve) => { waiting.set(key, resolve); }),
      // The page asks in an effect after it draws, so a drawn page may not have asked yet.
      arrive: async (key: string, value: T) => {
        await waitFor(() => expect(waiting.has(key)).toBe(true));
        const give = waiting.get(key)!;
        waiting.delete(key);
        await act(async () => { give(value); });
      },
    };
  }

  beforeEach(() => {
    overviewProps.mockClear();
    clearBenchmarks();
    useBenchmarkStore.setState({ choices: {} });
    useResultsViewStore.setState({ pending: null });
    getRunBenchmark.mockReset();
    getRunBenchmark.mockImplementation(async (id: string, symbol: string, request: object | null) => answer(id, symbol, request));
    vi.mocked(getRunCached).mockReset();
    vi.mocked(getRunCached).mockImplementation(async (_s, id) => RUNS[id] as never);
  });

  it("opens a link's period, keeps it in the link and through another section", async () => {
    open("/?session=s1&run=r2&tab=overview&period=1y");
    await screen.findByText("overview of r2");
    expect(overview().window).toMatchObject({ label: "1Y", i0: 2, i1: 4 });
    expect(query().get("period")).toBe("1y");
    fireEvent.click(screen.getByTestId("phone-tab-files"));
    fireEvent.click(screen.getByTestId("phone-tab-results"));
    await screen.findByText("overview of r2");
    expect(overview().window.label).toBe("1Y");
    expect(query().get("period")).toBe("1y");
  });

  it("the buttons and a tapped fall set the period, and the way back clears it", async () => {
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    expect(overview().window).toMatchObject({ full: true });
    tap("YTD");
    expect(overview().window.label).toBe("YTD");
    expect(query().get("period")).toBe("ytd");
    act(() => overview().onRangeChange(["2023-01-03", "2023-07-03"]));
    expect(overview().window).toMatchObject({ i0: 1, i1: 2 });
    expect(query().get("period")).toBe("2023-01-03..2023-07-03");
    expect(query().get("run")).toBe("r2");
    fireEvent.click(screen.getByRole("button", { name: "Back to the whole run" }));
    expect(overview().window.full).toBe(true);
    expect(query().get("period")).toBeNull();
  });

  it("opens no trades from the charts, and has one monthly table", async () => {
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    expect(overview().onOpenTrade).toBeUndefined();
    expect(overview().onSelectSymbol).toBeUndefined();
    expect(screen.getByTestId("return-spread")).toBeTruthy();
    expect(screen.getByTestId("exposure-chart")).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Monthly" })).toBeNull();
  });

  it("a period the run does not have shows the whole run, and comes back with a run that has it", async () => {
    open("/?session=s1&run=r1&period=2023-01-01..2023-12-31");
    await screen.findByText("overview of r1");
    expect(overview().window).toMatchObject({ label: "All", full: true });
    expect(screen.getByRole("radio", { name: "All" }).getAttribute("aria-checked")).toBe("true");
    expect(query().get("period")).toBeNull();
    pickRun("r2");
    await screen.findByText("overview of r2");
    expect(overview().window).toMatchObject({ i0: 1, i1: 2 });
    await waitFor(() => expect(query().get("period")).toBe("2023-01-01..2023-12-31"));
  });

  it("draws nothing of the old run while another loads, and a late run never replaces the picked one", async () => {
    const loads = held<never>();
    vi.mocked(getRunCached).mockImplementation((_s, id) => loads.ask(id));
    open("/?session=s1&run=r2&period=1y");
    await waitFor(() => expect(getRunCached).toHaveBeenCalledWith("s1", "r2"));
    // The link stays whole until its run is on screen.
    expect(query().get("period")).toBe("1y");
    pickRun("r1");
    await loads.arrive("r2", RUNS.r2 as never);
    expect(overviewProps).not.toHaveBeenCalled();
    expect(screen.queryByTestId("period-bar")).toBeNull();
    await loads.arrive("r1", RUNS.r1 as never);
    expect(screen.getByText("overview of r1")).toBeTruthy();
    pickRun("r2");
    expect(screen.queryByText(/overview of/)).toBeNull();
    expect(screen.queryByTestId("period-bar")).toBeNull();
    expect(query().get("run")).toBe("r1");
    await loads.arrive("r2", RUNS.r2 as never);
    expect(query().get("run")).toBe("r2");
    // No drawing ever mixed one run with the other's window.
    for (const [props] of overviewProps.mock.calls) expect(props.window.end).toBe(props.run.id === "r1" ? "2025-01-08" : "2024-06-03");
  });

  it("another script never asks for a run of the one before", async () => {
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    vi.mocked(getRunCached).mockClear();
    vi.mocked(runsApi.listRuns).mockResolvedValueOnce([{ id: "r9", session_id: "s2", run_number: 1, status: "completed", created_at: "2026-11-01T10:00:00" }] as never);
    act(() => { window.dispatchEvent(new CustomEvent("photondesk:open-session", { detail: { sessionId: "s2" } })); });
    expect(query().get("session")).toBe("s1");
    await screen.findByText("overview of r9");
    expect(vi.mocked(getRunCached).mock.calls).toEqual([["s2", "r9"]]);
  });

  it("keeps saved, none and picked apart", async () => {
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    expect(overview().run).toBe(RUNS.r2);
    expect(overview().benchmarkMetrics).toBeUndefined();
    pickBenchmark("none");
    expect(curves()).toEqual(["Combined"]);
    expect(overview().benchmarkMetrics).toBeNull();
    expect(getRunBenchmark).not.toHaveBeenCalled();
    pickBenchmark("SPY");
    expect(curves()).toEqual(["Combined"]);
    expect(overview().benchmarkMetrics).toBeNull();
    await waitFor(() => expect(curves()).toEqual(["Combined", "Benchmark: SPY"]));
    expect(overview().benchmarkMetrics.benchmark.CAGR).toBe(0.08);
    pickBenchmark("saved");
    expect(overview().run).toBe(RUNS.r2);
  });

  it("a period's numbers come from its own answer, the curve from the whole run, and late answers stay out", async () => {
    const asked = held<object>();
    getRunBenchmark.mockImplementation((id: string, _symbol: string, request: { start: string } | null) => asked.ask(`${id} ${request?.start ?? "all"}`));
    useBenchmarkStore.setState({ choices: { s1: "SPY" } });
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    await asked.arrive("r2 all", answer("r2", "SPY", null));
    tap("1Y");
    // The whole run's numbers never stand in for the period's.
    expect(overview().benchmarkMetrics).toBeNull();
    expect(curves()).toEqual(["Combined", "Benchmark: SPY"]);
    tap("YTD");
    await asked.arrive("r2 2023-06-04", answer("r2", "SPY", {}));
    expect(overview().benchmarkMetrics).toBeNull();
    pickRun("r1");
    await screen.findByText("overview of r1");
    await asked.arrive("r2 2024-01-01", answer("r2", "SPY", {}));
    expect(overview().benchmarkMetrics).toBeNull();
    expect(curves()).toEqual(["Combined"]);
    await asked.arrive("r1 all", answer("r1", "SPY", null));
    expect(curves()).toEqual(["Combined", "Benchmark: SPY"]);
    expect(overview().benchmarkMetrics.benchmark.CAGR).toBe(0.08);
  });

  it("a run saved without equity keeps its page, with no period to pick", async () => {
    vi.mocked(getRunCached).mockResolvedValue({ ...RUNS.r2, equity_series: null } as never);
    open("/?session=s1&run=r2");
    await screen.findByText("overview of r2");
    expect(overview().window).toBeNull();
    expect(screen.queryByTestId("period-bar")).toBeNull();
    expect(screen.queryByTestId("return-spread")).toBeNull();
  });

  it("a wider window opens what the phone shows now, not the link it came from", async () => {
    useResultsViewStore.setState({ pending: { sessionId: "s1", runId: "r1", tab: "monthly", period: "2020-01-01..2020-02-01" } });
    open("/?session=s1&run=r1&tab=monthly&period=2020-01-01..2020-02-01");
    await screen.findByText("overview of r1");
    pickRun("r2");
    await screen.findByText("overview of r2");
    tap("1Y");
    expect(useResultsViewStore.getState().pending).toEqual({ sessionId: "s1", runId: "r2", tab: "overview", period: "1y" });
  });

  it("also when the app was opened without a link", async () => {
    window.history.replaceState(null, "", "/");
    render(<PhoneShell sessions={sessions} loading={false} activeSessionId="s1" onSelectSession={vi.fn()} />);
    await screen.findByText("overview of r2");
    pickRun("r1");
    await screen.findByText("overview of r1");
    expect(useResultsViewStore.getState().pending).toMatchObject({ sessionId: "s1", runId: "r1", tab: "overview" });
  });
});
