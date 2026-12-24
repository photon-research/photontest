import { createHash } from "node:crypto";
import { expect, SIMPLE_MOMENTUM, test } from "./fixtures";

const TRADE_COUNT = 10_000;
const EQUITY_POINT_COUNT = 50_000;

function largeCompletedRun() {
  const dates = Array.from({ length: EQUITY_POINT_COUNT }, (_, i) =>
    new Date(Date.UTC(2000, 0, i + 1)).toISOString().slice(0, 10),
  );
  const equity = dates.map((_, i) => 100_000 + i * 2 + Math.sin(i / 23) * 1_000);
  const trades = Array.from({ length: TRADE_COUNT }, (_, i) => ({
    symbol: `SYM${String(i).padStart(5, "0")}`,
    strategy_name: i % 2 === 0 ? "Alpha" : "Beta",
    side: i % 3 === 0 ? "short" : "long",
    entry_date: i * 4,
    exit_date: i * 4 + 3,
    entry_date_idx: i * 4,
    exit_date_idx: i * 4 + 3,
    entry_price: 100 + (i % 100),
    exit_price: 101 + (i % 100),
    pnl: i % 3 === 0 ? -100 : 100,
    pnl_pct: i % 3 === 0 ? -0.01 : 0.01,
    bars_held: 3,
  }));
  return {
    id: "large-result-run",
    session_id: "large-result-session",
    run_number: 1,
    status: "completed",
    error_message: null,
    metrics: {
      Sharpe: 1.25,
      CAGR: 0.12,
      MaxDD: -0.08,
      Trades: TRADE_COUNT,
      PctWins: 0.6,
      ProfitFactor: 1.4,
    },
    equity_series: { dates, curves: { Combined: equity } },
    trades,
    duration_ms: 42_000,
    created_at: "2026-07-17T00:00:00Z",
    logs: [],
  };
}

test.describe("Large result budgets", () => {
  // The product assertions below remain tightly bounded. This outer budget also
  // includes the unusually slow cold Vite transform on Windows/synced-folder runners.
  test.setTimeout(300_000);

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("combined result remains bounded and interactive", async ({ api, desk, page }, testInfo) => {
    const session = await api.createSession({ name: "Large Result" });
    await api.updateSession(session.id, { portfolio_config: SIMPLE_MOMENTUM, data_source: "demo_etf" });
    const run = largeCompletedRun();
    const wirePayload = JSON.stringify(run);
    const payloadHash = createHash("sha256").update(wirePayload).digest("hex");

    await page.route("**/api/sessions/*/run", async (route) => {
      if (route.request().method() !== "POST") {
        await route.continue();
        return;
      }
      await route.fulfill({
        status: 201,
        contentType: "application/json",
        body: wirePayload,
      });
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    const renderStarted = performance.now();
    await page.getByTestId("run-backtest").click();
    await expect(page.getByText("1.25", { exact: true }).first()).toBeVisible({ timeout: 20_000 });
    const firstResultMs = performance.now() - renderStarted;

    await page.getByRole("tab", { name: "Trades", exact: true }).click();
    const tradeGrid = page.getByRole("grid", { name: "Trades" });
    await expect(tradeGrid).toBeVisible();
    const renderedRows = await tradeGrid.locator('tbody tr:not([aria-hidden="true"])').count();
    expect(renderedRows).toBeGreaterThan(0);
    expect(renderedRows).toBeLessThan(200);

    const interactionStarted = performance.now();
    await page.getByPlaceholder("Filter symbol...").fill("SYM04242");
    await expect(page.getByText("1 / 10,000")).toBeVisible({ timeout: 5_000 });
    const filterMs = performance.now() - interactionStarted;

    expect(firstResultMs).toBeLessThan(20_000);
    expect(filterMs).toBeLessThan(5_000);

    const browser = await page.evaluate(() => ({
      userAgent: navigator.userAgent,
      heapBytes: (performance as Performance & {
        memory?: { usedJSHeapSize?: number };
      }).memory?.usedJSHeapSize ?? null,
    }));
    const evidence = {
        scenario: {
          trades: TRADE_COUNT,
          equityPoints: EQUITY_POINT_COUNT,
          payloadBytes: Buffer.byteLength(wirePayload),
          payloadSha256: payloadHash,
        },
        measurements: { firstResultMs, filterMs, renderedRows, ...browser },
      };
    console.log(`LARGE_RESULT_EVIDENCE ${JSON.stringify(evidence)}`);
    await testInfo.attach("large-result-budget.json", {
      body: Buffer.from(JSON.stringify(evidence, null, 2)),
      contentType: "application/json",
    });
  });
});
