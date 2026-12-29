import { describe, it, expect, vi, beforeEach } from "vitest";

const { getRunPeriods, postStats, getMetricRegistry } = vi.hoisted(() => ({
  getRunPeriods: vi.fn(),
  postStats: vi.fn(),
  getMetricRegistry: vi.fn(),
}));
vi.mock("@/api/compare", () => ({ getRunPeriods, postStats, getMetricRegistry }));

import { generateReport, loadReportData, printReport, reportFileName, type ReportData } from "../report";
import { resolveRegistry } from "../metricRegistry";
import type { MetricRegistry, RunPeriods, StatsRow } from "@/types/compare";
import type { RunResult } from "@/types/run";

const REGISTRY_PAYLOAD: MetricRegistry = {
  groups: ["Returns", "Risk", "Trades"],
  metrics: [
    { key: "NetProfit", label: "Net Profit", group: "Returns", unit: "money", good_direction: "higher", description: "Final minus initial equity", order: 1 },
    { key: "ROR", label: "Annual Return", group: "Returns", unit: "pct", good_direction: "higher", description: "", order: 2 },
    { key: "MaxDD", label: "Max Drawdown", group: "Risk", unit: "pct", good_direction: "lower", description: "", order: 3 },
    { key: "MAR", label: "MAR Ratio", group: "Risk", unit: "ratio", good_direction: "higher", description: "", order: 4 },
    { key: "Sharpe", label: "Sharpe Ratio", group: "Risk", unit: "ratio", good_direction: "higher", description: "", order: 5 },
    { key: "Trades", label: "Trade Count", group: "Trades", unit: "int", good_direction: "neutral", description: "", order: 6 },
    { key: "PctWins", label: "Win Rate", group: "Trades", unit: "pct", good_direction: "higher", description: "", order: 7 },
    { key: "ProfitFactor", label: "Profit Factor", group: "Trades", unit: "ratio", good_direction: "higher", description: "", order: 8 },
    { key: "AvgExposure", label: "Avg Exposure", group: "Trades", unit: "pct", good_direction: "neutral", description: "", order: 9 },
    { key: "Final Equity", label: "Account", group: "Returns", unit: "money", good_direction: "higher", description: "", order: 10 },
  ],
};
const REGISTRY = resolveRegistry(REGISTRY_PAYLOAD);

function series(n: number, start: number, drift: number, wobble: number): number[] {
  return Array.from({ length: n }, (_, i) => start * (1 + drift * i) * (1 + wobble * Math.sin(i / 9)));
}

const N = 520;
const DATES = Array.from({ length: N }, (_, i) => new Date(Date.UTC(2021, 0, 1) + i * 2 * 86400000).toISOString().slice(0, 10));

const RUN: RunResult = {
  id: "run-1",
  session_id: "s1",
  run_number: 7,
  status: "completed",
  error_message: null,
  label: "wider stops & <tweaks>",
  metrics: {
    NetProfit: 48210.5,
    ROR: 14.21,
    MaxDD: -9.87,
    MAR: 1.44,
    Sharpe: 1.31,
    Trades: 412,
    PctWins: 56.2,
    ProfitFactor: null as unknown as number,
    AvgExposure: null as unknown as number,
    "Initial Capital": 100000,
  },
  equity_series: {
    dates: DATES,
    // The first key is a strategy: the report must still use the portfolio curve.
    curves: {
      "Strategy:Momentum": series(N, 50000, 0.0005, 0.05),
      Combined: series(N, 100000, 0.0009, 0.03),
      "Benchmark SPY": series(N, 100000, 0.0006, 0.04),
    },
  },
  trades: [],
  duration_ms: 84250,
  created_at: "2026-10-05T14:03:11Z",
  finished_at: "2026-10-05T14:04:35Z",
  logs: [],
  receipt: { result: { metric_states: { ProfitFactor: { status: "positive_infinity" } } } },
};

const YEARS = ["2021", "2022", "2023"];
const YEARLY: RunPeriods = {
  run_id: "run-1", freq: "Y", periods: YEARS,
  curves: { Combined: [18.4, -6.2, 12.9], "Strategy:Momentum": [1, 2, 3] },
  primary: "Combined",
};
const MONTH_LABELS = YEARS.flatMap((y) => Array.from({ length: 12 }, (_, m) => `${y}-${String(m + 1).padStart(2, "0")}`)).slice(0, 34);
const MONTHLY: RunPeriods = {
  run_id: "run-1", freq: "M", periods: MONTH_LABELS,
  curves: { Combined: MONTH_LABELS.map((_, i) => Math.round(Math.sin(i * 1.7) * 600) / 100) },
  primary: "Combined",
};

function statsRow(strategy: string | null, metrics: Record<string, number | null>, extra: Partial<StatsRow> = {}): StatsRow {
  return {
    run_id: "run-1", session_id: "s1", period: "Full", start: DATES[0], end: DATES[N - 1], bars: N,
    metrics, metric_states: {}, changed: [], strategy, is_portfolio: strategy === null, ...extra,
  };
}
const STRATEGY_ROWS: StatsRow[] = [
  statsRow(null, { NetProfit: 48210.5, ROR: 14.21, MaxDD: -9.87, MAR: 1.44, Sharpe: 1.31, Trades: 412, PctWins: 56.2, Expectancy: 0.31, ProfitFactor: 1.9, AvgExposure: 71.2 }, { contribution: 100, corr_to_book: 1 }),
  statsRow("Momentum", { NetProfit: 30100, ROR: 9.1, MaxDD: -12.4, MAR: 0.73, Sharpe: 0.98, Trades: 250, PctWins: 52.1, Expectancy: 0.22, ProfitFactor: null, AvgExposure: 44 }, { contribution: 62.4, corr_to_book: 0.81, metric_states: { ProfitFactor: { status: "positive_infinity" } } }),
  statsRow("<b>MeanRev</b>", { NetProfit: 18110.5, ROR: 5.3, MaxDD: -7.2, MAR: 0.74, Sharpe: 0.88, Trades: 162, PctWins: 61.7, Expectancy: 0.41, ProfitFactor: 1.6, AvgExposure: 27.2 }, { contribution: 37.6, corr_to_book: 0.42 }),
];

const DATA: ReportData = {
  registry: REGISTRY,
  yearly: YEARLY,
  monthly: MONTHLY,
  strategyRows: STRATEGY_ROWS,
  generatedAt: new Date(2026, 9, 6, 9, 30),
};

const NAME = 'Trend <Book> & "Co"';

describe("generateReport", () => {
  const html = generateReport(RUN, NAME, DATA);

  it("is a self-contained dark HTML document with header and footer", () => {
    expect(html).toContain("<!DOCTYPE html>");
    expect(html).toContain("background: #020617");
    expect(html).toContain("Run #7");
    expect(html).toContain("2021-01-01 → ");
    expect(html).toContain("2026-10-05 14:04");
    expect(html).toContain("1 min 24 s");
    expect(html).toContain("Generated by PhotonDesk");
    expect(html).toContain("2026-10-06 09:30");
    expect(html).not.toMatch(/<script|<link|src="http/);
  });

  it("escapes every string", () => {
    expect(html).toContain("Trend &lt;Book&gt; &amp; &quot;Co&quot;");
    expect(html).toContain("wider stops &amp; &lt;tweaks&gt;");
    expect(html).toContain("&lt;b&gt;MeanRev&lt;/b&gt;");
    expect(html).not.toContain("<Book>");
    expect(html).not.toContain("<b>MeanRev");
  });

  it("plots the portfolio curve, not the first key, plus a dashed benchmark and a drawdown strip", () => {
    expect(html).toContain('class="equity" data-curve="Combined"');
    expect(html).not.toContain('data-curve="Strategy:Momentum"');
    expect(html).toContain('class="bench" data-curve="Benchmark SPY"');
    expect(html).toContain("stroke-dasharray");
    expect(html).toContain('class="ddarea"');
  });

  it("shows every registry group with registry labels and formats", () => {
    for (const group of REGISTRY_PAYLOAD.groups) expect(html).toContain(`<h3>${group}</h3>`);
    expect(html).toContain("Net Profit");
    expect(html).toContain("Max Drawdown");
    expect(html).toContain("14.2%"); // ROR, one decimal
    expect(html).toContain(">412<"); // Trades unit int
    // Unknown engine keys land in an "Other" group under their own name.
    expect(html).toContain("<h3>Other</h3>");
    expect(html).toContain("Initial Capital");
  });

  it.each([
    [{ "Final Equity": 81581, ProfitFactor: 0.9 }, "neg", "neg"],
    [{ "Final Equity": 118419, ProfitFactor: 1.1 }, "pos", "pos"],
  ])("a loss is red and a gain green, also where the number is above zero: %o", (numbers, account, factor) => {
    const page = new DOMParser().parseFromString(
      generateReport({ ...RUN, metrics: { ...RUN.metrics, ...numbers } as Record<string, number> }, NAME, DATA), "text/html");
    const colour = (label: string) => [...page.querySelectorAll(".kv tr")].find((row) => row.querySelector(".lbl")!.textContent === label)!
      .querySelector(".val")!.className.replace("val", "").trim();
    expect([colour("Account"), colour("Profit Factor")]).toEqual([account, factor]);
    expect(colour("Win Rate")).toBe(""); // the share of winners alone is neither
  });

  it("renders ∞ for a positive-infinity state and — for a missing value", () => {
    expect(html).toMatch(/Profit Factor<\/td><td class="val [^"]*">∞</);
    expect(html).toMatch(/Avg Exposure<\/td><td class="val [^"]*">—</);
  });

  it("renders the yearly and the year x month tables from the primary curve", () => {
    expect(html).toContain('class="grid-table yearly"');
    expect(html).toContain("18.40%");
    expect(html).toContain("-6.20%");
    expect(html).not.toContain(">1.00%<"); // strategy curve value from the Y call
    expect(html).toContain('class="grid-table monthly"');
    expect(html).toContain("<th class=\"num\">Dec</th>");
    expect(html).toMatch(/rgba\(16,185,129,/);
    expect(html).toMatch(/rgba\(239,68,68,/);
  });

  it("renders the strategy table with a bold portfolio row and registry columns", () => {
    expect(html).toContain('class="grid-table strategies"');
    expect(html).toContain('<tr class="book"><td>Portfolio</td>');
    expect(html).toContain("Contribution %");
    expect(html).toContain("Corr to book");
    expect(html).toContain("62.4%");
    expect(html).toContain("0.81");
    expect(html).toContain("Sharpe Ratio");
  });

  it("still renders when the strategies fetch failed", () => {
    const out = generateReport(RUN, NAME, { ...DATA, strategyRows: null });
    expect(out).toContain("Strategy statistics not available.");
    expect(out).toContain("Generated by PhotonDesk");
  });

  it("skips the strategy section for a run without strategy rows", () => {
    const out = generateReport(RUN, NAME, { ...DATA, strategyRows: [STRATEGY_ROWS[0]] });
    expect(out).not.toContain("<h2>Strategies</h2>");
  });

  it("notes missing periods and a missing equity curve", () => {
    const out = generateReport({ ...RUN, equity_series: null }, NAME, { ...DATA, yearly: null, monthly: null });
    expect(out).toContain("No equity curve stored");
    expect(out).toContain("Period returns not available.");
    expect(out).not.toContain("<svg");
  });

  it("writes a sample report when WRITE_SAMPLE_REPORT=1", async () => {
    if (process.env.WRITE_SAMPLE_REPORT !== "1") return;
    const fs = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const output = fs.mkdtempSync(join(tmpdir(), "photondesk-report-"));
    fs.writeFileSync(join(output, "sample_report.html"), html);
  });
});

describe("report loading", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getMetricRegistry.mockResolvedValue(REGISTRY_PAYLOAD);
    getRunPeriods.mockImplementation((_id: string, freq: string) => Promise.resolve(freq === "Y" ? YEARLY : MONTHLY));
    postStats.mockRejectedValue(new Error("boom"));
  });

  it("loadReportData fetches in parallel and turns a failed fetch into null", async () => {
    const data = await loadReportData(RUN);
    expect(getRunPeriods).toHaveBeenCalledWith("run-1", "Y");
    expect(getRunPeriods).toHaveBeenCalledWith("run-1", "M");
    expect(postStats).toHaveBeenCalledWith({ run_ids: ["run-1"], period: "full", scope: "strategies" });
    expect(data.yearly).toBe(YEARLY);
    expect(data.strategyRows).toBeNull();
  });

  it("printReport opens the window before any await", async () => {
    const write = vi.fn();
    const fake = { closed: false, document: { write, open: vi.fn(), close: vi.fn() }, focus: vi.fn(), print: vi.fn() };
    const open = vi.spyOn(window, "open").mockReturnValue(fake as unknown as Window);
    const done = printReport(RUN, NAME);
    expect(open).toHaveBeenCalledTimes(1);
    expect(write.mock.calls[0][0]).toContain("Building report…");
    await done;
    expect(write.mock.calls[1][0]).toContain("Generated by PhotonDesk");
    expect(fake.print).toHaveBeenCalled();
    open.mockRestore();
  });

  it("says under the header that a part of the history is simulated", async () => {
    const data = await loadReportData(RUN);
    const simulated = { until: "2006-06-20", note: "Simulated history, not real prices: SSO & more",
      real: { first_day: "2006-06-21", annual_return_pct: 9.5, max_drawdown_pct: 40.25, sharpe: 0.6 } };
    const top = generateReport({ ...RUN, rts: { data_used: { simulated } } } as unknown as typeof RUN, NAME, data).split("<h2>")[0];
    expect(top).toContain("Simulated history, not real prices: SSO &amp; more. On real prices alone, from 2006-06-21: 9.50% a year, max drawdown 40.25%, Sharpe 0.60");
    expect(generateReport(RUN, NAME, data)).not.toContain("imulated");
  });

  it("builds a safe file name", () => {
    expect(reportFileName(RUN, "My Book / v2")).toBe("My_Book_v2_run7.html");
  });
});
