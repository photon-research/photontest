import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, expect, ApiHelper } from "./fixtures";

// G2 + G5: the run header and baseline, and links. An RTS script with Funding
// runs twice; the first run is pinned as the baseline; the second shows its
// change per stat card and the baseline as a dashed curve; the address bar
// holds run, tab and baseline, and a reload lands on the same screen.
// Set RESULTS_HEADER_SHOTS=<dir> to save screenshots of the header, the cards
// and the chart.

const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;
const shots = process.env.RESULTS_HEADER_SHOTS;

const script = (quantity: number) => `Import:
    DataSource: CSV
    CSVFile: funded.csv
    CSVFields: Date,Time,Symbol,Open,High,Low,Close,Volume,funding_rate
    BarSize: Hourly
    SaveAs: funded.rtd
Settings:
    DataFile: funded.rtd
    AccountSize: 100000
    BarSize: Hourly
    Funding: FundingFee
Data:
    Trend: MA(C, 24)
Strategy: TrendLong
    Side: Long
    EntrySetup: C > Trend and C[1] <= Trend[1]
    ExitRule: C < Trend or BarsHeld >= 24
    QtyType: Percent
    Quantity: ${quantity}
    MaxPositions: 2
`;

/** Two coins, 20 days of hourly bars, a funding settlement every 8 hours. */
function funded(): string {
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const rows: string[] = [];
  for (const [symbol, start] of [["BTC", 100], ["ETH", 50]] as const) {
    let price = start;
    for (let i = 0; i < 24 * 20; i += 1) {
      const t = new Date(Date.UTC(2025, 0, 4) + i * 3600_000);
      price *= Math.exp(rand() * 0.02 + 0.0004);
      const day = t.toISOString().slice(0, 10);
      const hour = t.toISOString().slice(11, 16);
      const rate = t.getUTCHours() % 8 === 0 ? 0.0001 : 0;
      const p = price.toFixed(4);
      rows.push(`${day},${hour},${symbol},${p},${(price * 1.004).toFixed(4)},${(price * 0.996).toFixed(4)},${p},1000,${rate}`);
    }
  }
  return `Date,Time,Symbol,Open,High,Low,Close,Volume,funding_rate\n${rows.join("\n")}\n`;
}

test.describe("Run header, baseline and links", () => {
  test.use({ colorScheme: "dark" });
  let engineAvailable = false;
  let folder = "";
  let rootId = "";

  test.beforeAll(async ({ request }) => {
    engineAvailable = await new ApiHelper(request).isEngineAvailable();
    folder = fs.mkdtempSync(path.join(os.tmpdir(), "photondesk-results-header-"));
    fs.writeFileSync(path.join(folder, "funded.csv"), funded());
    fs.writeFileSync(path.join(folder, "trend.rts"), script(40));
    const resp = await request.post(`${backend}/api/library/roots`, { data: { path: folder, label: "Header E2E" } });
    expect(resp.ok()).toBeTruthy();
    rootId = (await resp.json()).id;
    if (shots) fs.mkdirSync(shots, { recursive: true });
  });

  test.afterAll(async ({ request }) => {
    if (rootId) await request.delete(`${backend}/api/library/roots/${rootId}`);
    fs.rmSync(folder, { recursive: true, force: true });
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("two runs, pin the first, see deltas and the dashed baseline, reload the link", async ({ desk, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(600_000);
    await page.setViewportSize({ width: 1600, height: 1000 });

    await desk.goto();
    await desk.switchSidebar("library");
    await page.locator("select").filter({ hasText: "Header E2E" }).selectOption({ label: "Header E2E" });
    await page.locator('[data-library-path="trend.rts"]').click();
    const [created] = await Promise.all([
      page.waitForResponse((r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST"),
      page.getByText("Open as Session").click(),
    ]);
    const session = await created.json();
    await expect(page.getByTestId("rts-run-test")).toBeVisible({ timeout: 30_000 });

    const runTest = async (shot?: string) => {
      const [started] = await Promise.all([
        page.waitForResponse((r) => r.url().endsWith(`/api/sessions/${session.id}/run`)),
        page.getByTestId("rts-run-test").click(),
      ]);
      const run = await started.json();
      // The slim progress row: phase, message and the run timer.
      await expect(page.getByTestId("run-progress")).toBeVisible({ timeout: 30_000 });
      if (shots && shot) await page.getByTestId("run-progress").screenshot({ path: path.join(shots, shot) });
      let stored: any = run;
      await expect.poll(async () => {
        stored = await (await request.get(`${backend}/api/sessions/${session.id}/runs/${run.id}`)).json();
        return stored.status;
      }, { timeout: 300_000 }).toMatch(/^(completed|failed|cancelled)$/);
      expect(stored.status, stored.error_message).toBe("completed");
      await expect(page.getByTestId("rts-run-test")).toBeEnabled({ timeout: 30_000 });
      return stored;
    };

    const first = await runTest();
    expect(first.rts.data_used.origin).toBe("script");
    expect(first.rts.funding).toBeLessThan(0);
    // The second run sizes positions differently, so every money number moves.
    const put = await request.put(`${backend}/api/sessions/${session.id}/source`, {
      data: { source_text: script(25), source_format: "rts" },
    });
    expect(put.ok()).toBeTruthy();
    const second = await runTest("run-progress.png");

    // The header names the run, money in and out, the data and the funding.
    const header = page.getByTestId("run-header");
    await expect(header).toContainText(`#${second.run_number}`, { timeout: 30_000 });
    await expect(page.getByTestId("run-header-data")).toContainText("Data: funded.csv (960 rows");
    await expect(page.getByTestId("run-header-funding")).toContainText("paid");
    await expect(header).toContainText("2 symbols");
    await expect(header).toContainText("480 bars");

    // Pin the first run as the baseline.
    await page.getByTestId("run-history-strip").locator(`[data-run-id="${first.id}"]`).click();
    await expect(header).toContainText(`#${first.run_number}`);
    await Promise.all([
      page.waitForResponse((r) => r.url().includes(`/runs/${first.id}/promote`)),
      header.getByRole("button", { name: /Pin as baseline/ }).click(),
    ]);
    await expect(page.getByTestId("run-header-baseline")).toHaveText("Baseline");
    await expect(page.getByTestId("strip-baseline-badge")).toHaveCount(1);
    const tags = (await (await request.get(`${backend}/api/sessions/${session.id}/runs`)).json())
      .map((r: { id: string; tags: string[] }) => [r.id, r.tags]);
    expect(tags).toEqual([[first.id, ["baseline"]], [second.id, []]]);

    // The second run: each card's change vs the baseline, the dashed curve.
    await page.getByTestId("run-history-strip").locator(`[data-run-id="${second.id}"]`).click();
    await expect(header).toContainText(`#${second.run_number}`);
    await expect(page.getByTestId("run-header-compare")).toHaveText(/^vs (just now|\d+m ago)$/);
    const cards = page.getByTestId("stat-cards");
    await expect(cards.locator("[data-kpi='Funding'] [data-kpi-delta]")).toBeVisible({ timeout: 30_000 });
    await expect(cards.locator("[data-kpi='NetProfit'] [data-kpi-delta]")).toBeVisible();
    // Less money at work pays less funding: the change is an improvement.
    expect(second.rts.funding).toBeGreaterThan(first.rts.funding);
    await expect(cards.locator("[data-kpi='Funding'] [data-kpi-delta]")).toHaveClass(/text-positive/);
    const chart = page.getByRole("img", { name: /Equity curve over time/ });
    await expect(page.getByRole("group", { name: "Curves shown" }).getByText(`Baseline #${first.run_number}`)).toBeVisible({ timeout: 30_000 });
    const dashed = await chart.locator("path.js-line").evaluateAll((paths) =>
      paths.filter((p) => (p as SVGPathElement).style.strokeDasharray !== "").length,
    );
    expect(dashed).toBeGreaterThan(0);
    if (shots) {
      await header.screenshot({ path: path.join(shots, "run-header.png") });
      await cards.screenshot({ path: path.join(shots, "stat-cards-baseline-deltas.png") });
      await chart.screenshot({ path: path.join(shots, "equity-dashed-baseline.png") });
      await page.screenshot({ path: path.join(shots, "results-overview.png") });
    }

    // The address bar holds the view; a reload lands on the same run and tab.
    await page.getByRole("tab", { name: "Trades" }).click();
    await expect.poll(() => new URL(page.url()).searchParams.toString()).toBe(
      new URLSearchParams({ session: session.id, run: second.id, tab: "trades", baseline: first.id }).toString(),
    );
    const link = page.url();
    await page.reload();
    await expect(page.getByTestId("run-header")).toContainText(`#${second.run_number}`, { timeout: 60_000 });
    await expect(page.getByRole("tab", { name: "Trades" })).toHaveAttribute("aria-selected", "true");
    expect(page.url()).toBe(link);

    // A fresh tab opened on the link lands there too.
    const other = await page.context().newPage();
    await other.setViewportSize({ width: 1600, height: 1000 });
    await other.goto(link);
    await expect(other.getByTestId("run-header")).toContainText(`#${second.run_number}`, { timeout: 60_000 });
    await expect(other.getByRole("tab", { name: "Trades" })).toHaveAttribute("aria-selected", "true");
    await other.close();
  });
});
