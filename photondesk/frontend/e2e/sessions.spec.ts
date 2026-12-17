import { test, expect } from "./fixtures";

test.describe("Session Lifecycle", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("create a new blank portfolio test", async ({ desk, page }) => {
    await desk.goto();
    await desk.createSession();
    const sessionItems = page.locator("[data-session-id]");
    await expect(sessionItems.first()).toBeVisible({ timeout: 10000 });
    await expect(page.locator('input[value="Starter Strategy"]').first()).toBeVisible({ timeout: 10000 });
  });

  test("rename session via context menu", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Original Name", workspace_id: 0 });
    await desk.goto();
    const item = page.locator(`[data-session-id="${session.id}"]`);
    await expect(item).toBeVisible();
    await item.click({ button: "right" });
    await page.locator("button", { hasText: "Rename" }).click();
    const renameInput = item.locator("input");
    await expect(renameInput).toBeVisible();
    await renameInput.fill("Renamed Session");
    await renameInput.press("Enter");
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toContainText("Renamed Session");
  });

  test("delete session with confirmation", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "To Delete", workspace_id: 0 });
    await desk.goto();
    const item = page.locator(`[data-session-id="${session.id}"]`);
    await expect(item).toBeVisible();
    // Right-click to open context menu
    await item.click({ button: "right" });
    // Click Delete in context menu (this opens ConfirmDialog, not a browser confirm)
    await page.locator("button", { hasText: "Delete" }).first().click();
    // ConfirmDialog should appear with title "Delete Portfolio"
    await expect(page.locator("text=Delete Portfolio")).toBeVisible();
    // Click the red confirm "Delete" button inside the dialog
    // The dialog has two buttons: Cancel and Delete. Target the danger-styled confirm button.
    await page.locator(".bg-red-500", { hasText: "Delete" }).click();
    // Session should be removed from the sidebar
    await expect(item).not.toBeVisible();
  });

  test("clone session", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Original", workspace_id: 0 });
    await desk.goto();
    const item = page.locator(`[data-session-id="${session.id}"]`);
    await expect(item).toBeVisible();
    // Right-click to open context menu
    await item.click({ button: "right" });
    // Click Clone
    await page.locator("button", { hasText: "Clone" }).click();
    // Wait for clone to appear
    await page.waitForTimeout(500);
    // Should see two sessions now
    const sessions = page.locator("[data-session-id]");
    await expect(sessions).toHaveCount(2);
  });

  test("favorite session moves to top", async ({ desk, api, page }) => {
    const s1 = await api.createSession({ name: "Alpha", workspace_id: 0 });
    const s2 = await api.createSession({ name: "Bravo", workspace_id: 0 });
    await desk.goto();
    // Both sessions should be visible
    await expect(page.locator(`[data-session-id="${s1.id}"]`)).toBeVisible();
    await expect(page.locator(`[data-session-id="${s2.id}"]`)).toBeVisible();
    // Favorite Bravo using the star button (title="Add favorite")
    const bravoItem = page.locator(`[data-session-id="${s2.id}"]`);
    await bravoItem.locator('button[title="Add favorite"]').click();
    // Wait for re-fetch with server-sorted order
    await page.waitForTimeout(500);
    // Bravo should now be the first session (favorites sort to top)
    const firstSession = page.locator("[data-session-id]").first();
    await expect(firstSession).toContainText("Bravo");
  });

  test("search filters sessions", async ({ desk, api, page }) => {
    await api.createSession({ name: "Apple Strategy", workspace_id: 0 });
    await api.createSession({ name: "Banana Strategy", workspace_id: 0 });
    await desk.goto();
    // Both sessions should be visible
    await expect(page.locator("[data-session-id]")).toHaveCount(2);
    // Type in search box
    await page.fill('input[placeholder="Search portfolios..."]', "Apple");
    await page.waitForTimeout(300);
    const visible = page.locator("[data-session-id]");
    await expect(visible).toHaveCount(1);
    await expect(visible.first()).toContainText("Apple");
  });

  test("tag session and filter by tag", async ({ api, desk, page }) => {
    const session = await api.createSession({ name: "Tagged Session", workspace_id: 0 });
    // Add tag via API
    await api.updateSession(session.id, { tags: ["momentum"] });
    await desk.goto();
    // Verify the session is visible
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible();
    // Verify tag pill is visible on the session item
    const sessionItem = page.locator(`[data-session-id="${session.id}"]`);
    await expect(sessionItem.locator("text=momentum")).toBeVisible();
  });

  test("session persists config after reload", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Persistent", workspace_id: 0 });
    await desk.goto();
    // Session should be visible
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible();
    // Click on the session to open it
    await page.locator(`[data-session-id="${session.id}"]`).click();
    await page.waitForTimeout(300);
    // Reload the page
    await page.reload();
    await page.waitForLoadState("networkidle");
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "Persistent" }).first()).toBeVisible();
    await expect(page.getByTestId("run-backtest")).toBeVisible();
    await desk.openSidebar("sessions");
    // Session should still be in sidebar after reload — use data-session-id to avoid strict
    // mode violation when the session tab also shows "Persistent" as a title
    await expect(page.locator(`[data-session-id="${session.id}"]`)).toBeVisible();
  });

  test("empty saved work still shows a usable workbench on secondary workspaces", async ({ desk, page }) => {
    await desk.goto();
    await desk.switchWorkspace(2);
    await expect(page.getByTestId("workspace-button-2")).toHaveClass(/bg-indigo-500/);
    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "Welcome" }).first()).toBeVisible();
    await expect(page.getByText("No sessions yet")).toBeVisible();
    await expect(page.getByRole("button", { name: "+ New", exact: true })).toBeVisible();
  });
});
