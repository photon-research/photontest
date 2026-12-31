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
});
