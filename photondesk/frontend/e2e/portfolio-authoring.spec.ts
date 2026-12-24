import { test, expect } from "./fixtures";

test.describe("Portfolio authoring", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("user can create a blank portfolio test in the UI, edit it, run it, and see results", async ({ desk, page }) => {
    await desk.goto();
    await page.getByRole("button", { name: "+ New", exact: true }).click();
    await page.getByText("Blank PTS Script").click();

    const strategyName = page.locator('input[value="Starter Strategy"]').first();
    await expect(strategyName).toBeVisible({ timeout: 10000 });
    await strategyName.fill("ui_authored");

    const indicators = page.getByPlaceholder("Comma-separated: ma, rsi, atr").first();
    await indicators.fill("ma");

    const runButton = page.getByTestId("run-backtest");
    await runButton.click();

    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
  });
});
