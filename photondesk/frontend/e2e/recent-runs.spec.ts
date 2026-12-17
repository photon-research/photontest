import { test, expect } from "./fixtures";

// The Recent Runs overview is now the run browser of the global Compare tab.

test.describe("Compare tab (all runs)", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("opens from the activity bar", async ({ desk, page }) => {
    await desk.goto();
    await page.click('button[title="Compare runs"]');
    await expect(page.getByRole("complementary", { name: "Run browser" })).toBeVisible({ timeout: 10000 });
    await expect(page.getByText("Tick runs on the left to compare them")).toBeVisible();
  });

  test("opens from the command palette", async ({ desk, page }) => {
    await desk.goto();
    await desk.openCommandPalette();
    await page.getByPlaceholder("Type a command...").fill("compare");
    await page.getByRole("button", { name: "Open Compare (all runs)" }).click();
    await expect(page.getByRole("complementary", { name: "Run browser" })).toBeVisible({ timeout: 10000 });
  });
});
