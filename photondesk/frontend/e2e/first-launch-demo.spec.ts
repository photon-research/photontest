import { test, expect, ApiHelper } from "./fixtures";

// A new install opens the starter script and tests it by itself, so results show without a click.
test.describe("First launch", () => {
  // A cold start compiles the engine and the editor before the run ends.
  test.setTimeout(180_000);

  test("opens the starter script with its results", async ({ page, request }) => {
    const api = new ApiHelper(request);
    test.skip(!(await api.isEngineAvailable()), "photontest engine not available");
    await api.cleanup();
    await page.goto("/", { waitUntil: "domcontentloaded" });

    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "first_strategy" }).first()).toBeVisible({ timeout: 60000 });
    await expect(page.getByTestId("rts-run-test")).toBeVisible({ timeout: 60000 });
    await expect(page.locator(".cm-content")).toContainText("Strategy:");
    await expect(page.locator('[data-kpi="CAGR"]')).toBeVisible({ timeout: 60000 });
    await expect(page.getByText("Loading session...")).toHaveCount(0);
  });
});
