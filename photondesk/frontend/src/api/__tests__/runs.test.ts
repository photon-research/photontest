import { describe, it, expect, vi, beforeEach } from "vitest";
import { startRun, listRuns, getRun, listRecentRuns, getRunBars, probeSession, exportSessionCode, exportRunCode } from "../runs";

const mockFetch = vi.fn();
globalThis.fetch = mockFetch;

beforeEach(() => {
  mockFetch.mockReset();
});

describe("startRun", () => {
  it("posts to /api/sessions/{id}/run", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          id: "r001",
          session_id: "s001",
          run_number: 1,
          status: "completed",
          metrics: { Sharpe: 1.42 },
        }),
    });
    const result = await startRun("s001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/run",
      expect.objectContaining({ method: "POST" }),
    );
    expect(result.status).toBe("completed");
  });

  it("includes run overrides such as RTS engine options", async () => {
    mockFetch.mockResolvedValueOnce({ ok: true, json: () => Promise.resolve({ id: "r2", status: "running" }) });
    await startRun("s001", "rts_test", { engine_options: { core: "rust" } });
    const opts = mockFetch.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(opts.body as string)).toEqual({ kind: "rts_test", engine_options: { core: "rust" } });
  });
});

describe("listRuns", () => {
  it("fetches run list for session", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve([
          { id: "r001", run_number: 1, status: "completed" },
        ]),
    });
    const runs = await listRuns("s001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/runs",
      expect.objectContaining({ method: "GET" }),
    );
    expect(runs).toHaveLength(1);
  });
});

describe("getRun", () => {
  it("fetches single run by id", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          id: "r001",
          session_id: "s001",
          run_number: 1,
          status: "completed",
          metrics: { Sharpe: 1.42 },
        }),
    });
    const run = await getRun("s001", "r001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/runs/r001",
      expect.objectContaining({ method: "GET" }),
    );
    expect(run.metrics?.Sharpe).toBe(1.42);
  });

  it.each([[{}], [{ dates: [], curves: {} }], [null]])("a run saved without equity (%j) has none", async (equity_series) => {
    mockFetch.mockResolvedValueOnce({ ok: true, json: () => Promise.resolve({ id: "r1", metrics: { CAGR: 1 }, equity_series }) });
    expect(await getRun("s1", "r1")).toEqual({ id: "r1", metrics: { CAGR: 1 }, equity_series: null });
  });

  it("keeps a run's equity as it is", async () => {
    const run = { id: "r1", equity_series: { dates: ["2024-01-02"], curves: { Combined: [1] } } };
    mockFetch.mockResolvedValueOnce({ ok: true, json: () => Promise.resolve(run) });
    expect(await getRun("s1", "r1")).toBe(run);
  });
});

describe("listRecentRuns", () => {
  it("fetches /api/runs with no params and returns the {items,total} envelope", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () => Promise.resolve({ items: [], total: 0 }),
    });
    const page = await listRecentRuns();
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/runs",
      expect.objectContaining({ method: "GET" }),
    );
    expect(page.items).toEqual([]);
    expect(page.total).toBe(0);
  });

  it("builds a query string from params and parses the {items,total} response", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          items: [
            {
              id: "r1",
              session_id: "s1",
              session_name: "Alpha",
              run_number: 3,
              status: "completed",
              created_at: "2026-06-15T00:00:00Z",
              duration_ms: 1000,
              sharpe: 2.1,
              cagr: 0.3,
              max_dd: -0.1,
              cagr_mdd: 300,
              trades: 8,
              win_rate: 60,
              profit_factor: 2.2,
              warning_count: 0,
            },
          ],
          total: 42,
        }),
    });
    const page = await listRecentRuns({ sort: "sharpe", order: "desc", limit: 25, q: "Alph" });
    const url = mockFetch.mock.calls[0][0] as string;
    expect(url.startsWith("/api/runs?")).toBe(true);
    expect(url).toContain("sort=sharpe");
    expect(url).toContain("order=desc");
    expect(url).toContain("limit=25");
    expect(url).toContain("q=Alph");
    expect(page.items).toHaveLength(1);
    expect(page.total).toBe(42);
    expect(page.items[0].session_name).toBe("Alpha");
    expect(page.items[0].sharpe).toBe(2.1);
  });

  it("omits empty/undefined params from the query string", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () => Promise.resolve({ items: [], total: 0 }),
    });
    await listRecentRuns({ sort: "created_at", status: "", session_id: undefined });
    const url = mockFetch.mock.calls[0][0] as string;
    expect(url).toContain("sort=created_at");
    expect(url).not.toContain("status=");
    expect(url).not.toContain("session_id=");
  });
});

describe("probeSession", () => {
  it("posts to /api/sessions/{id}/probe with no body when no expression", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({ data_source: "demo_etf", max_dates: 1500, strategies: [], error: null }),
    });
    const out = await probeSession("s001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/probe",
      expect.objectContaining({ method: "POST", body: undefined }),
    );
    expect(out.data_source).toBe("demo_etf");
  });

  it("includes the expression override in the request body", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          data_source: "demo_etf",
          max_dates: 1500,
          strategies: [
            {
              name: "S1",
              entry_setup: "RSI(2) < 5",
              total_bars: 100,
              entry_matches: 3,
              match_rate: 0.03,
              symbols_with_matches: 1,
              total_symbols: 2,
              sampled: true,
              error: null,
            },
          ],
          error: null,
        }),
    });
    const out = await probeSession("s001", "RSI(2) < 5");
    const opts = mockFetch.mock.calls[0][1] as RequestInit;
    expect(JSON.parse(opts.body as string)).toEqual({ expression: "RSI(2) < 5" });
    expect(out.strategies[0].entry_matches).toBe(3);
  });
});

describe("exportSessionCode", () => {
  it("posts to /api/sessions/{id}/export-code and returns {filename,code}", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({ filename: "Alpha.py", code: "print('hi')\n" }),
    });
    const out = await exportSessionCode("s001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/export-code",
      expect.objectContaining({ method: "POST" }),
    );
    expect(out.filename).toBe("Alpha.py");
    expect(out.code).toContain("print");
  });
});

describe("exportRunCode", () => {
  it("posts to /api/sessions/{id}/runs/{rid}/export-code", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({ filename: "Alpha.py", code: "# code\n" }),
    });
    const out = await exportRunCode("s001", "r001");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s001/runs/r001/export-code",
      expect.objectContaining({ method: "POST" }),
    );
    expect(out.filename).toBe("Alpha.py");
  });
});

describe("getRunBars", () => {
  it("fetches OHLC bars for a symbol", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          symbol: "SPY",
          bars: [
            { time: "2020-01-02", open: 100, high: 102, low: 99, close: 101, volume: 1000 },
          ],
        }),
    });
    const result = await getRunBars("s1", "r1", "SPY");
    const url = mockFetch.mock.calls[0][0] as string;
    expect(url.startsWith("/api/sessions/s1/runs/r1/bars?")).toBe(true);
    expect(url).toContain("symbol=SPY");
    expect(result.symbol).toBe("SPY");
    expect(result.bars).toHaveLength(1);
    expect(result.bars[0].close).toBe(101);
  });

  it("includes start and end in the query when provided", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () => Promise.resolve({ symbol: "QQQ", bars: [] }),
    });
    await getRunBars("s1", "r1", "QQQ", "2020-06-01", "2020-06-30");
    const url = mockFetch.mock.calls[0][0] as string;
    expect(url).toContain("symbol=QQQ");
    expect(url).toContain("start=2020-06-01");
    expect(url).toContain("end=2020-06-30");
  });
});
