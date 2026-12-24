import { test, expect } from "./fixtures";

test.describe("Product boundary walkthrough", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("selects a real file without implying point-in-time certification", async ({ desk, page }) => {
    await desk.goto();
    await desk.createSession();

    await page.getByRole("button", { name: "Demo ETF" }).click();
    await expect(page.getByText(/ordinary CSV\/parquet inputs are not point-in-time certified/i)).toBeVisible();
    await page.getByRole("button", { name: /e2e_prices\.csv/i }).click();

    await expect(page.getByRole("button", { name: "e2e_prices.csv" })).toBeVisible();
    await page.getByRole("button", { name: "e2e_prices.csv" }).click();
    await expect(page.getByText(/validated PIT claim requires a bound sidecar/i)).toBeVisible();
  });

  test("shows dedicated-account deployment setup when live entry is enabled", async ({ desk, page }) => {
    await page.route("**/api/live/status", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          available: true,
          kill_switch_active: false,
          deployment_count: 0,
          active_deployment_count: 0,
          alert_count: 0,
          daemon_url: "stub",
        }),
      });
    });
    await page.route("**/api/live/deployments", async (route) => {
      await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
    });

    await desk.goto();

    const liveEntry = page.getByTitle("Live Trading");
    if (await liveEntry.count() === 0) {
      // An explicit VITE_PHOTONDESK_LIVE=off (or another explicit value) hides the entry.
      await expect(liveEntry).toHaveCount(0);
      return;
    }

    await liveEntry.click();
    await expect(page.getByText("Dedicated-account scheduled execution")).toBeVisible({ timeout: 60_000 });
    await page.getByRole("button", { name: "+ New Deployment" }).click();

    await expect(page.getByRole("heading", { name: "New dedicated-account deployment" })).toBeVisible();
    await expect(page.getByLabel("Dedicated account ref *")).toBeVisible();
    await expect(page.getByText(/This deployment exclusively owns the named broker account/)).toBeVisible();
    await page.getByRole("button", { name: "Create disabled" }).click();
    await expect(page.getByText("Name, portfolio, broker, and dedicated account are required.")).toBeVisible();
  });
});
