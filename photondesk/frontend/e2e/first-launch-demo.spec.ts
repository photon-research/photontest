import { test, expect, ApiHelper } from "./fixtures";

test.describe("First-launch demo", () => {
  // A clean Windows/Vite cache can spend over a minute compiling the editor
  // before the real demo run begins. Keep the product assertions bounded, but
  // give this cold-start test enough total budget to reach its 60s run gate.
  test.setTimeout(180_000);

  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("first launch seeds a runnable demo", async ({ page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    // Vite may still be compiling large lazy chunks during a cold Windows run;
    // the product is usable once the DOM is ready, even if the browser's load
    // event is delayed by those background requests.
    await page.goto("/", { waitUntil: "domcontentloaded" });

    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "Momentum Demo" }).first()).toBeVisible({ timeout: 60000 });
    await expect(page.locator("text=Loading session...")).toHaveCount(0, { timeout: 15000 });
    const runButton = page.getByTestId("run-backtest");
    await expect(runButton).toBeVisible({ timeout: 60000 });
    await expect(page.locator("text=Validation errors")).toHaveCount(0);

    await runButton.click();

    await expect(page.locator("text=Running...")).toBeVisible({ timeout: 5000 }).catch(() => {
      // Runs can complete before the transient running state paints.
    });

    await expect(page.locator("[data-kpi]").first()).toBeVisible({ timeout: 60000 });
  });
});
