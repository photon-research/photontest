import { test, expect } from "./fixtures";

test.describe("Bulk Operations", () => {
  test.beforeEach(async ({ api }) => {
    // Start each test with a clean slate
    await api.cleanup();
  });

  test("enter select mode shows checkboxes", async ({ page, desk, api }) => {
    // Create a session so there is something to select
    await api.createSession({ name: "Session A" });
    await desk.goto();

    // Verify the "Select" button is visible and checkboxes are not
    const selectBtn = page.getByText("Select", { exact: true });
    await expect(selectBtn).toBeVisible({ timeout: 5000 });
    await expect(page.locator('[data-session-id] input[type="checkbox"]')).toHaveCount(0);

    // Click "Select" to enter select mode
    await selectBtn.click();

    // Button text should change to "Done"
    await expect(page.getByText("Done", { exact: true })).toBeVisible();

    // Checkboxes should now appear on session items
    await expect(page.locator('[data-session-id] input[type="checkbox"]')).toHaveCount(1);
  });

  test("multi-select and bulk delete", async ({ page, desk, api }) => {
    // Create 3 sessions via API
    await api.createSession({ name: "Keep Me" });
    await api.createSession({ name: "Delete Me 1" });
    await api.createSession({ name: "Delete Me 2" });

    await desk.goto();

    // Verify all 3 sessions are visible
    await expect(page.locator("[data-session-id]")).toHaveCount(3, { timeout: 5000 });

    // Enter select mode
    await page.getByText("Select", { exact: true }).click();
    await expect(page.getByText("Done", { exact: true })).toBeVisible();

    // Select the 2 sessions to delete by clicking their checkboxes
    const deleteMe1Row = page.locator('[data-session-id]', { hasText: "Delete Me 1" });
    const deleteMe2Row = page.locator('[data-session-id]', { hasText: "Delete Me 2" });

    await deleteMe1Row.locator('input[type="checkbox"]').click();
    await deleteMe2Row.locator('input[type="checkbox"]').click();

    // Counter should show "2 of 3"
    await expect(page.getByText("2 of 3")).toBeVisible();

    // Click the bulk delete button
    const deleteBtn = page.getByText(/Delete 2 selected/);
    await expect(deleteBtn).toBeVisible();
    await deleteBtn.click();

    // ConfirmDialog should appear
    await expect(page.getByText("Delete 2 sessions?")).toBeVisible();
    await expect(page.getByText("This cannot be undone")).toBeVisible();

    // Confirm deletion
    // The confirm button inside the dialog has label "Delete"
    const confirmBtn = page
      .getByRole("dialog")
      .getByRole("button", { name: "Delete", exact: true });
    await confirmBtn.click();

    // Should exit select mode and only 1 session remains
    await expect(page.locator("[data-session-id]")).toHaveCount(1, { timeout: 5000 });
    await expect(page.locator("[data-session-id]", { hasText: "Keep Me" })).toHaveCount(1);
    await expect(page.locator("[data-session-id]", { hasText: "Delete Me 1" })).toHaveCount(0);
    await expect(page.locator("[data-session-id]", { hasText: "Delete Me 2" })).toHaveCount(0);

    // Should have exited select mode (no checkboxes)
    await expect(page.locator('[data-session-id] input[type="checkbox"]')).toHaveCount(0);
  });

  test("select all checkbox selects all sessions", async ({ page, desk, api }) => {
    // Create 3 sessions
    await api.createSession({ name: "Alpha" });
    await api.createSession({ name: "Beta" });
    await api.createSession({ name: "Gamma" });

    await desk.goto();
    await expect(page.locator("[data-session-id]")).toHaveCount(3, { timeout: 5000 });

    // Enter select mode
    await page.getByText("Select", { exact: true }).click();
    await expect(page.getByText("Done", { exact: true })).toBeVisible();

    // Counter should show "0 of 3" initially
    await expect(page.getByText("0 of 3")).toBeVisible();

    // The select-all checkbox is in the bottom toolbar area (not inside a session row).
    // It is the checkbox inside the border-t footer area with the "X of Y" counter.
    const selectAllCheckbox = page
      .locator('input[type="checkbox"].accent-indigo-500');
    await expect(selectAllCheckbox).toBeVisible();
    await selectAllCheckbox.click();

    // Counter should show "3 of 3"
    await expect(page.getByText("3 of 3")).toBeVisible();

    // All individual checkboxes should be checked
    const sessionCheckboxes = page.locator('[data-session-id] input[type="checkbox"]');
    await expect(sessionCheckboxes).toHaveCount(3);
    for (let i = 0; i < 3; i++) {
      await expect(sessionCheckboxes.nth(i)).toBeChecked();
    }

    // Bulk delete button should reflect count
    await expect(page.getByText(/Delete 3 selected/)).toBeVisible();
  });

  test("exit select mode hides checkboxes", async ({ page, desk, api }) => {
    // Create a session so select mode has content
    await api.createSession({ name: "Persist" });
    await desk.goto();
    await expect(page.locator("[data-session-id]")).toHaveCount(1, { timeout: 5000 });

    // Enter select mode
    await page.getByText("Select", { exact: true }).click();
    await expect(page.locator('[data-session-id] input[type="checkbox"]')).toHaveCount(1);

    // Select the session
    await page.locator('[data-session-id] input[type="checkbox"]').click();
    await expect(page.getByText("1 of 1")).toBeVisible();

    // Exit select mode by clicking "Done"
    await page.getByText("Done", { exact: true }).click();

    // Checkboxes should disappear
    await expect(page.locator('[data-session-id] input[type="checkbox"]')).toHaveCount(0);

    // "Select" button should be back
    await expect(page.getByText("Select", { exact: true })).toBeVisible();

    // The select-all checkbox should also be gone
    await expect(page.locator('input[type="checkbox"].accent-indigo-500')).toHaveCount(0);

    // Session should still exist (no deletion happened)
    await expect(page.locator("[data-session-id]", { hasText: "Persist" })).toHaveCount(1);
  });
});
