import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, expect, ApiHelper } from "./fixtures";
import type { Locator, Page } from "@playwright/test";

// G3 + G4: one results period for every tab, and the new tabs. An RTS script
// with a long and a short strategy runs on 4.5 years of daily bars; changing
// the period changes the cards, and every tab shows the same numbers for it;
// a drag picks a range; a reload lands on the same period.
// Set RESULTS_TABS_SHOTS=<dir> to save a screenshot of each tab.

const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;
const shots = process.env.RESULTS_TABS_SHOTS;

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
    Quantity: 30
    MaxPositions: 2
Strategy: DipShort
    Side: Short
    EntrySetup: C < Fast and Fast < Slow
    ExitRule: C > Fast or BarsHeld >= 10
    QtyType: Percent
    Quantity: 20
    MaxPositions: 2
`;

/** Four symbols, weekdays from 2021-01-04 to 2025-06-30. */
function daily(): string {
  let seed = 11;
  const rand = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  const rows: string[] = [];
  for (const [symbol, start, drift] of [["AAA", 100, 0.0004], ["BBB", 50, 0.0002], ["CCC", 80, -0.0001], ["DDD", 30, 0.0003]] as const) {
    let price = start;
    for (let t = Date.UTC(2021, 0, 4); t <= Date.UTC(2025, 5, 30); t += 86_400_000) {
      const d = new Date(t);
      if (d.getUTCDay() === 0 || d.getUTCDay() === 6) continue;
      const open = price;
      price *= Math.exp(rand() * 0.03 + drift);
      rows.push(`${d.toISOString().slice(0, 10)},${symbol},${open.toFixed(4)},${(Math.max(open, price) * 1.005).toFixed(4)},${(Math.min(open, price) * 0.995).toFixed(4)},${price.toFixed(4)},100000`);
    }
  }
  return `Date,Symbol,Open,High,Low,Close,Volume\n${rows.join("\n")}\n`;
}

const card = (page: Page, key: string) => page.locator(`[data-testid='stat-cards'] [data-kpi='${key}'] span.font-semibold`);
const num = (text: string) => Number(text.replace(/[^0-9.\-]/g, ""));

async function cardValues(page: Page): Promise<Record<string, string>> {
  const out: Record<string, string> = {};
  for (const key of ["CAGR", "MaxDD", "Sharpe", "Trades", "Final Equity"]) out[key] = (await card(page, key).textContent()) ?? "";
  return out;
}

/** A tab, and a view inside it when named. */
async function openTab(page: Page, ...names: string[]) {
  for (const name of names) await page.getByRole("tab", { name, exact: true }).click();
}

/** A number of the full table on Overview. */
const stat = async (page: Page, key: string) => num((await page.locator(`[data-metric='${key}'] td`).nth(1).textContent()) ?? "");

/** The plot area of a chart wrapper (Plotly's drag layer). */
const dragLayer = (chart: Locator) => chart.locator(".nsewdrag").first();

test.describe("Results period and tabs", () => {
  test.use({ colorScheme: "dark" });
  let engineAvailable = false;
  let folder = "";
  let rootId = "";

  test.beforeAll(async ({ request }) => {
    engineAvailable = await new ApiHelper(request).isEngineAvailable();
    folder = fs.mkdtempSync(path.join(os.tmpdir(), "photondesk-results-tabs-"));
    fs.writeFileSync(path.join(folder, "daily.csv"), daily());
    fs.writeFileSync(path.join(folder, "book.rts"), script);
    const resp = await request.post(`${backend}/api/library/roots`, { data: { path: folder, label: "Tabs E2E" } });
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

  test("a period changes every tab consistently, a drag picks a range, a reload keeps it", async ({ desk, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(600_000);
    await page.setViewportSize({ width: 1600, height: 1200 });

    await desk.goto();
    await desk.switchSidebar("library");
    // Let the first root's tree load before switching roots (else it can land after the switch).
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: 30_000 });
    await page.locator("select").filter({ hasText: "Tabs E2E" }).selectOption({ label: "Tabs E2E" });
    await page.locator('[data-library-path="book.rts"]').click();
    const [created] = await Promise.all([
      page.waitForResponse((r) => r.url().endsWith("/api/sessions") && r.request().method() === "POST"),
      page.getByText("Open as Session").click(),
    ]);
    const session = await created.json();
    await expect(page.getByTestId("rts-run-test")).toBeVisible({ timeout: 30_000 });
    const runTest = async () => {
      const [started] = await Promise.all([
        page.waitForResponse((r) => r.url().endsWith(`/api/sessions/${session.id}/run`)),
        page.getByTestId("rts-run-test").click(),
      ]);
      const run = await started.json();
      let result: any = run;
      await expect.poll(async () => {
        result = await (await request.get(`${backend}/api/sessions/${session.id}/runs/${run.id}`)).json();
        return result.status;
      }, { timeout: 300_000 }).toMatch(/^(completed|failed|cancelled)$/);
      expect(result.status, result.error_message).toBe("completed");
      await expect(page.getByTestId("run-header")).toContainText(`Run ${result.run_number}`, { timeout: 60_000 });
      return result;
    };
    await runTest();

    // The key numbers and the chart are on a laptop's first screen, beside the script.
    await page.setViewportSize({ width: 1366, height: 768 });
    const top = async (locator: Locator) => (await locator.first().boundingBox())!.y;
    await expect(page.getByRole("img", { name: /Equity curve over time/ }).locator(".js-plotly-plot")).toBeVisible({ timeout: 30_000 });
    expect(await top(page.locator("[data-kpi]"))).toBeLessThan(130);
    expect(await top(page.locator(".js-plotly-plot"))).toBeLessThan(330);
    await expect(page.getByTestId("rts-source-editor")).toBeVisible();
    // Drag the bar between them; the width is kept.
    const separator = page.getByRole("separator", { name: "Editor width" });
    const from = (await separator.boundingBox())!;
    await page.mouse.move(from.x + 2, from.y + 200);
    await page.mouse.down();
    await page.mouse.move(from.x + 102, from.y + 200, { steps: 4 });
    await page.mouse.up();
    expect((await separator.boundingBox())!.x).toBeCloseTo(from.x + 100, -1);
    expect(await page.evaluate(() => Number(localStorage.getItem("photondesk:editor-width")))).toBeGreaterThan(34);
    // Too narrow for both: the results, and the editor with one key.
    await page.setViewportSize({ width: 1000, height: 768 });
    await expect(page.getByTestId("rts-source-editor")).toBeHidden();
    await expect(page.locator("[data-kpi]").first()).toBeVisible();
    await page.keyboard.press("Control+e");
    await expect(page.getByTestId("rts-source-editor")).toBeVisible();
    await expect(page.locator("[data-kpi]").first()).toBeHidden();
    await page.keyboard.press("Control+e");
    await page.setViewportSize({ width: 1600, height: 1200 });

    // Record the P&L breakdown for the Breakdown tab (a slower run).
    await openTab(page, "Strategies", "Breakdown");
    await page.getByTestId("rts-record-pnl").check();
    const stored = await runTest();
    // More room for the results.
    await page.getByRole("button", { name: "Hide editor" }).click();
    await openTab(page, "Overview");

    // All: the saved metrics.
    await expect(card(page, "Trades")).toHaveText(String(stored.metrics.Trades), { timeout: 30_000 });
    const all = await cardValues(page);
    if (shots) await page.screenshot({ path: path.join(shots, "overview-all.png") });

    // 1Y: the cards change to the last year's numbers.
    await page.getByRole("radio", { name: "1Y" }).click();
    await expect(card(page, "Trades")).not.toHaveText(all.Trades, { timeout: 30_000 });
    const oneYear = await cardValues(page);
    const [netProfit, avgExposure] = [await stat(page, "NetProfit"), await stat(page, "AvgExposure")];
    expect(oneYear.CAGR).not.toBe(all.CAGR);
    expect(num(oneYear.Trades)).toBeLessThan(num(all.Trades));
    await expect(page.getByTestId("period-span")).toContainText("2024-07-01 → 2025-06-30");
    await expect.poll(() => new URL(page.url()).searchParams.get("period")).toBe("1y");
    if (shots) await page.screenshot({ path: path.join(shots, "overview-1y.png") });

    // The shared cursor: hovering the equity chart moves the readout and the drawdown hover.
    const equity = page.getByRole("img", { name: /Equity curve over time/ });
    const drawdown = page.getByRole("img", { name: /Drawdown over time/ });
    await equity.scrollIntoViewIfNeeded();
    const box = (await dragLayer(equity).boundingBox())!;
    const lastDate = await page.locator("[data-readout='date']").textContent();
    await page.mouse.move(box.x + box.width * 0.4, box.y + box.height / 2);
    await expect(page.locator("[data-readout='date']")).not.toHaveText(lastDate ?? "", { timeout: 10_000 });
    // The drawdown chart draws the cursor line at the hovered date.
    await expect.poll(() => drawdown.locator(".shapelayer path").count(), { timeout: 10_000 }).toBeGreaterThan(0);
    if (shots) await page.screenshot({ path: path.join(shots, "overview-shared-cursor.png") });
    await page.getByRole("radio", { name: "Log" }).click();
    await expect.poll(() => equity.locator(".yaxislayer-above text").count()).toBeGreaterThan(0);
    await page.getByRole("radio", { name: "Lin" }).click();

    // Periods: the 1Y row shows the cards' numbers.
    await openTab(page, "Periods");
    const row = page.locator("[data-period-row='1y']");
    await expect(row).toHaveAttribute("aria-selected", "true", { timeout: 30_000 });
    for (const key of ["CAGR", "MaxDD", "Sharpe", "Trades"]) {
      await expect(row.locator(`[data-metric='${key}']`)).toHaveText(oneYear[key]);
    }
    await expect(page.locator("[data-period-row='all'] [data-metric='Trades']")).toHaveText(all.Trades);
    await page.getByTestId("periods-years-toggle").click();
    await expect(page.locator("[data-period-row='2023']")).toBeVisible({ timeout: 30_000 });
    if (shots) await page.screenshot({ path: path.join(shots, "tab-periods.png") });

    // Trades: the trades that closed in the period.
    await openTab(page, "Trades");
    await expect(page.getByTestId("trades-count")).toHaveText(`${oneYear.Trades} / ${oneYear.Trades}`);
    await expect(page.getByRole("columnheader", { name: "Reason" })).toBeVisible();
    if (shots) await page.screenshot({ path: path.join(shots, "tab-trades.png") });

    // By symbol: the total row holds the same trades.
    await openTab(page, "Strategies", "By symbol");
    await expect(page.locator("[data-row-key='All symbols'] td").nth(1)).toHaveText(oneYear.Trades);
    if (shots) await page.screenshot({ path: path.join(shots, "tab-symbols.png") });
    await page.locator("[data-row-key='AAA']").click();
    await expect(page.getByRole("tab", { name: "Trades", exact: true })).toHaveAttribute("aria-selected", "true");
    await expect(page.getByPlaceholder("Filter symbol...")).toHaveValue("AAA");

    // Exposure: the period's average gross is the Overview's AvgExp.
    await openTab(page, "Periods", "Exposure");
    const avg = page.locator("[data-exposure='Average gross']");
    await expect(avg).toBeVisible({ timeout: 30_000 });
    expect(Math.abs(num((await avg.textContent()) ?? "") - avgExposure)).toBeLessThanOrEqual(0.06);
    if (shots) await page.screenshot({ path: path.join(shots, "tab-exposure.png") });

    // Periods has the months too: only the period's years, and their average.
    await openTab(page, "Years, months and falls");
    await expect(page.getByTestId("exit-reasons")).toBeVisible();
    const heatYears = await page.getByTestId("periods-view").locator(".js-plotly-plot").first().evaluate((el: any) => el.data[0].y);
    expect(heatYears).toEqual(["2024", "2025", "Average"]);
    if (shots) await page.screenshot({ path: path.join(shots, "tab-monthly.png") });

    // The moving windows are read when opened; an old link to them comes with them open.
    await expect(page.getByTestId("rolling-tab")).toHaveCount(0);
    await page.getByTestId("moving-windows").locator("summary").click();
    await expect(page.getByTestId("rolling-sharpe").locator(".js-plotly-plot")).toBeVisible({ timeout: 30_000 });
    if (shots) await page.screenshot({ path: path.join(shots, "tab-rolling.png") });
    await openTab(page, "Strategies", "Correlation");
    await page.locator("[data-pair-button]").first().click();
    await expect(page.getByTestId("pair-rolling-correlation").locator(".js-plotly-plot")).toBeVisible({ timeout: 30_000 });
    if (shots) await page.screenshot({ path: path.join(shots, "tab-correlation.png") });

    // Breakdown: the period's portfolio P&L is the Overview's net profit; the parts add up; a view goes into the link.
    await openTab(page, "Strategies", "Breakdown");
    const bookPnl = page.locator("[data-view-row='portfolio:'] [data-col='pnl']");
    await expect(bookPnl).toBeVisible({ timeout: 30_000 });
    expect(Math.abs(num((await bookPnl.textContent()) ?? "") - netProfit)).toBeLessThanOrEqual(1);
    await expect(page.locator("[data-view-row='residual:']")).toBeVisible();
    await expect(page.getByTestId("breakdown-checks")).toContainText("Long + Short + residual");
    await expect(page.getByTestId("breakdown-checks")).not.toContainText("differs");
    await page.getByTestId("view-picker").getByRole("button", { name: "TrendLong" }).click();
    await expect.poll(() => new URL(page.url()).searchParams.get("view")).toBe("strategy:TrendLong");
    await expect(page.getByTestId("breakdown-chart")).toContainText("Contribution: TrendLong");
    if (shots) await page.screenshot({ path: path.join(shots, "tab-breakdown.png") });

    // Strategies follow the period.
    await openTab(page, "Strategies", "All");
    await expect(page.getByTestId("strategies-follow-period")).toContainText("2024-07-01 → 2025-06-30");
    await expect(page.getByRole("grid", { name: "Strategy statistics" }).getByText("TrendLong")).toBeVisible({ timeout: 30_000 });
    const years = page.getByRole("grid", { name: "Year by strategy returns" });
    await expect(years.getByText("2025", { exact: true })).toBeVisible({ timeout: 30_000 });
    await expect(years.getByText("2023", { exact: true })).toHaveCount(0);
    if (shots) await page.screenshot({ path: path.join(shots, "tab-strategies.png") });

    // Drag a range on the equity chart.
    await openTab(page, "Overview");
    await page.getByRole("radio", { name: "All" }).click();
    await expect(card(page, "Trades")).toHaveText(all.Trades, { timeout: 30_000 });
    await equity.scrollIntoViewIfNeeded();
    const full = (await dragLayer(equity).boundingBox())!;
    await page.mouse.move(full.x + full.width * 0.3, full.y + full.height / 2);
    await page.mouse.down();
    await page.mouse.move(full.x + full.width * 0.45, full.y + full.height / 2, { steps: 8 });
    await page.mouse.move(full.x + full.width * 0.6, full.y + full.height / 2, { steps: 8 });
    await page.mouse.up();
    await expect(page.getByTestId("period-custom")).toBeVisible({ timeout: 10_000 });
    await expect.poll(() => new URL(page.url()).searchParams.get("period") ?? "").toMatch(/^\d{4}-\d{2}-\d{2}\.\.\d{4}-\d{2}-\d{2}$/);
    await expect(card(page, "Trades")).not.toHaveText(all.Trades, { timeout: 30_000 });
    const custom = await cardValues(page);
    const customText = await page.getByTestId("period-custom").textContent();
    if (shots) await page.screenshot({ path: path.join(shots, "overview-dragged-range.png") });

    // A reload lands on the same period and the same numbers.
    const link = page.url();
    await page.reload();
    await expect(page.getByTestId("period-custom")).toHaveText(customText ?? "", { timeout: 60_000 });
    await expect(card(page, "Trades")).toHaveText(custom.Trades, { timeout: 30_000 });
    expect(await cardValues(page)).toEqual(custom);
    expect(page.url()).toBe(link);

    // A double-click on the chart goes back to the whole run.
    await page.getByRole("img", { name: /Equity curve over time/ }).scrollIntoViewIfNeeded();
    const again = (await dragLayer(page.getByRole("img", { name: /Equity curve over time/ })).boundingBox())!;
    await expect(async () => {  // a chart that was just redrawn listens a moment later
      await page.mouse.dblclick(again.x + again.width / 2, again.y + again.height / 2);
      await expect(page.getByTestId("period-custom")).toHaveCount(0, { timeout: 3_000 });
    }).toPass({ timeout: 30_000 });
    await expect(card(page, "Trades")).toHaveText(all.Trades, { timeout: 30_000 });
  });
});
