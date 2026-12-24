import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, expect, ApiHelper } from "./fixtures";

// Plan 4.1/4.3 in PhotonDesk: run a small RTS script, sweep two of its numbers
// at random (10 variants) and read the tiles, the fan and the table; then run
// each part alone and see the trades the book missed.
// Set ROBUSTNESS_SHOTS=<dir> to save screenshots.

const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;
const shots = process.env.ROBUSTNESS_SHOTS;

// Combined MaxPositions 2 makes the book refuse entries the parts take alone.
const script = `Import:
    DataSource: CSV
    CSVFile: daily.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    SaveAs: daily.rtd
Settings:
    DataFile: daily.rtd
    AccountSize: 100000
Data:
    Fast: MA(C, 10)
    Slow: MA(C, 40)
Strategy: TrendLong
    Side: Long
    EntrySetup: Fast > Slow and C > Fast
    ExitRule: Fast < Slow
    QtyType: Percent
    Quantity: 40
    MaxPositions: 2
Strategy: DipShort
    Side: Short
    EntrySetup: C < Fast and Fast < Slow
    ExitRule: C > Fast or BarsHeld >= 10
    QtyType: Percent
    Quantity: 30
    MaxPositions: 2
StatsGroup: Both
    Using: TrendLong, DipShort
Combined:
    MaxPositions: 2
`;

/** Three symbols, weekdays of 2023 and 2024. */
function daily(): string {
  let seed = 7;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const rows: string[] = [];
  for (const [symbol, start, drift] of [["AAA", 100, 0.0004], ["BBB", 50, 0.0001], ["CCC", 80, -0.0002]] as const) {
    let price = start;
    for (let t = Date.UTC(2023, 0, 2); t <= Date.UTC(2024, 11, 31); t += 86_400_000) {
      const d = new Date(t);
      if (d.getUTCDay() === 0 || d.getUTCDay() === 6) continue;
      const open = price;
      price *= Math.exp(rand() * 0.03 + drift);
      rows.push(`${d.toISOString().slice(0, 10)},${symbol},${open.toFixed(4)},${(Math.max(open, price) * 1.005).toFixed(4)},${(Math.min(open, price) * 0.995).toFixed(4)},${price.toFixed(4)},100000`);
    }
  }
  return `Date,Symbol,Open,High,Low,Close,Volume\n${rows.join("\n")}\n`;
}

test.describe("Robustness and Alone", () => {
  test.use({ colorScheme: "dark" });
  let engineAvailable = false;
  let folder = "";
  let rootId = "";

  test.beforeAll(async ({ request }) => {
    engineAvailable = await new ApiHelper(request).isEngineAvailable();
    folder = fs.mkdtempSync(path.join(os.tmpdir(), "photondesk-robustness-"));
    fs.writeFileSync(path.join(folder, "daily.csv"), daily());
    fs.writeFileSync(path.join(folder, "book.rts"), script);
    const resp = await request.post(`${backend}/api/library/roots`, { data: { path: folder, label: "Robustness E2E" } });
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

  test("a 10-variant random sweep shows tiles, fan and table; alone runs show missed trades", async ({ desk, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(900_000);
    await page.setViewportSize({ width: 1600, height: 1200 });

    await desk.goto();
    await desk.switchSidebar("library");
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: 30_000 });
    await page.locator("select").filter({ hasText: "Robustness E2E" }).selectOption({ label: "Robustness E2E" });
    await page.locator('[data-library-path="book.rts"]').click();
    const [created] = await Promise.all([
      page.waitForResponse((r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST"),
      page.getByText("Open as Session").click(),
    ]);
    const session = await created.json();
    await expect(page.getByTestId("rts-run-test")).toBeVisible({ timeout: 30_000 });
    const [started] = await Promise.all([
      page.waitForResponse((r) => r.url().endsWith(`/api/sessions/${session.id}/run`)),
      page.getByTestId("rts-run-test").click(),
    ]);
    const run = await started.json();
    await expect.poll(async () => (await (await request.get(`${backend}/api/sessions/${session.id}/runs/${run.id}`)).json()).status,
      { timeout: 300_000 }).toBe("completed");
    const hideLogs = page.getByRole("button", { name: "Hide Logs" });
    if (await hideLogs.isVisible().catch(() => false)) await hideLogs.click();

    // Robustness: the script's numbers; a click on a line shows it in the editor.
    await page.getByRole("tab", { name: "Robustness" }).click();
    await page.getByTestId("fold-sweep").locator("summary").click();
    const tab = page.getByTestId("robustness-tab");
    await expect(tab.getByLabel("Vary data · fast")).toBeVisible({ timeout: 30_000 });
    await tab.locator("[data-number='data.slow@11:17']").getByRole("button", { name: "line 11" }).click();
    await expect.poll(() => page.evaluate(() => window.getSelection()?.toString() ?? "")).toBe("40");
    await page.getByRole("button", { name: "Hide editor" }).click();

    await tab.getByLabel("Vary data · fast").check();
    await tab.getByLabel("Vary data · slow").check();
    await tab.getByLabel("Number of variants").fill("10");
    await expect(tab.getByText("10 variants")).toBeVisible();
    if (shots) await page.screenshot({ path: path.join(shots, "robustness-form.png") });
    await tab.getByTestId("sweep-start").click();
    await expect(tab.getByTestId("job-progress")).toBeVisible({ timeout: 30_000 });
    if (shots) await page.screenshot({ path: path.join(shots, "robustness-running.png") });
    await expect(tab.getByTestId("sweep-results")).toBeVisible({ timeout: 600_000 });

    const tileText = (key: string) => tab.locator(`[data-tile='${key}'] .font-mono`).textContent();
    await expect(tab.locator("[data-tile='variants']")).toBeVisible();
    expect(await tileText("variants")).toBe("10");
    expect(await tileText("cagr-median")).toMatch(/%$/);
    expect(await tileText("cagr-worst5")).toMatch(/%$/);
    expect(await tileText("worst-dd")).toMatch(/%$/);
    // The open run is the script as written when no variant repeats it.
    expect(await tileText("cagr-written")).toMatch(/%$/);
    await expect(tab.getByText("Equity fan")).toBeVisible();
    await expect(tab.getByText("Return and drawdown")).toBeVisible();
    await expect(tab.getByRole("grid", { name: "Sweep variants" }).locator("tbody tr")).toHaveCount(10);
    if (shots) {
      await page.screenshot({ path: path.join(shots, "robustness-results.png") });
      await tab.evaluate((el) => { el.scrollTop = el.scrollHeight; });
      await page.screenshot({ path: path.join(shots, "robustness-fan-table.png") });
    }

    // Even steps over the same two numbers: 3 x 3 = 9 variants on a grid, with
    // one-number curves and the two-number map; the picker keeps the first sweep.
    await tab.getByRole("button", { name: "New sweep" }).click();
    await tab.getByRole("radio", { name: "Even steps" }).click();
    await tab.getByLabel("Vary data · fast").check();
    await tab.getByLabel("Vary data · slow").check();
    await tab.getByLabel("Steps per number").fill("3");
    await expect(tab.getByText("9 variants")).toBeVisible();
    await tab.getByTestId("sweep-start").click();
    await expect(tab.getByTestId("job-progress")).toBeVisible({ timeout: 30_000 });
    await expect(tab.getByTestId("sweep-results")).toBeVisible({ timeout: 600_000 });
    await expect(tab.getByText("One number at a time")).toBeVisible();
    await expect(tab.getByText("Two numbers together")).toBeVisible();
    await expect(tab.getByText("The equity fan is drawn for random sweeps.")).toBeVisible();
    await expect(tab.getByRole("grid", { name: "Sweep variants" }).locator("tbody tr")).toHaveCount(9);
    await expect(tab.getByLabel("Earlier sweeps").locator("option")).toHaveCount(2);
    if (shots) {
      await tab.evaluate((el) => { el.scrollTop = 0; });
      await page.screenshot({ path: path.join(shots, "robustness-grid.png") });
    }

    // Each part alone, measured against the open run.
    await page.getByRole("tab", { name: "Strategies" }).click();
    await page.getByRole("tab", { name: "Alone" }).click();
    const alone = page.getByTestId("alone-tab");
    const [aloneStarted] = await Promise.all([
      page.waitForResponse((r) => r.url().endsWith(`/api/sessions/${session.id}/alone-runs`)),
      alone.getByTestId("alone-start").click(),
    ]);
    expect(aloneStarted.status()).toBe(201);
    expect(JSON.parse(aloneStarted.request().postData() ?? "{}")).toEqual({ portfolio_run_id: run.id, engine_options: {} });
    await expect(alone.getByTestId("missed-trades")).toBeVisible({ timeout: 600_000 });
    const parts = alone.getByRole("grid", { name: "Each part alone and in the book" });
    await expect(parts.getByText("TrendLong")).toBeVisible();
    await expect(parts.getByText("DipShort")).toBeVisible();
    await expect(parts.getByText("Both")).toBeVisible();
    const heading = await alone.getByTestId("missed-trades").locator("div").first().textContent();
    expect(Number(/Missed trades: (\d+)/.exec(heading ?? "")?.[1])).toBeGreaterThan(0);
    await expect(alone.getByRole("group", { name: "Reasons" }).getByRole("button").first()).toBeVisible();
    await expect(alone.getByRole("grid", { name: "Missed trades" }).locator("tbody tr").first()).toBeVisible();
    if (shots) await page.screenshot({ path: path.join(shots, "alone-missed.png") });
  });
});
