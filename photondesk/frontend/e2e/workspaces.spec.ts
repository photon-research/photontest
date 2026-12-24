import { test, expect } from "./fixtures";

test.describe("Workspaces", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("click workspace 2 button switches workspace", async ({ page }) => {
    await page.goto("/");
    await page.waitForLoadState("networkidle");

    // Click workspace 2 button
    const ws2 = page.getByTestId("workspace-button-2");
    await ws2.click();

    // The button should now be highlighted (bg-indigo-500)
    await expect(ws2).toHaveClass(/bg-indigo-500/);
  });

  test("create session in workspace 1 does not appear in workspace 2", async ({ page, desk }) => {
    await desk.goto();

    // Ensure we're in workspace 1
    await desk.switchWorkspace(1);

    // Create a session
    await desk.createSession();
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "Blank PTS Script" }).first()).toBeVisible({ timeout: 10000 });

    // Switch to workspace 2
    await desk.switchWorkspace(2);

    // The workspace should remain empty rather than inheriting workspace 1 state.
    await expect(page.getByTestId("workspace-button-2")).toHaveClass(/bg-indigo-500/);
    await expect(page.getByText("No scripts yet")).toBeVisible({ timeout: 15000 });
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "Blank PTS Script" })).toHaveCount(0);
    await expect(page.locator("[data-session-id]")).toHaveCount(0, { timeout: 3000 });
  });

  test("empty secondary workspace does not seed the onboarding demo", async ({ page }) => {
    await page.goto("/");
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "first_strategy" }).first()).toBeVisible({ timeout: 15000 });

    const ws2 = page.getByTestId("workspace-button-2");
    await ws2.click();

    await expect(page.locator("[data-session-id]")).toHaveCount(0, { timeout: 5000 });
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "first_strategy" })).toHaveCount(0);
  });
});
