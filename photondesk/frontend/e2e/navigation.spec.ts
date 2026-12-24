import { test, expect } from "./fixtures";

test.describe("Navigation & Settings", () => {
  test.beforeEach(async ({ api, page }) => {
    await api.cleanup();
    await page.addInitScript(() => {
      window.localStorage.setItem("photondesk-theme", "dark");
    });
  });

  test("theme toggle changes data-theme attribute", async ({ page, desk }) => {
    await desk.goto();

    // Switch to settings sidebar to access the theme toggle
    await desk.switchSidebar("settings");

    // Verify initial theme is dark
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");

    // Click the theme toggle button (shows "Dark" text when in dark mode)
    await page.getByRole("button", { name: /Dark|Light/ }).click();

    // Should now be light
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  });

  test("theme round-trip dark -> light -> paper -> dark", async ({ page, desk }) => {
    await desk.goto();
    await desk.switchSidebar("settings");

    // Start dark
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");

    // Toggle to light
    await page.getByRole("button", { name: /Dark|Light/ }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "light");

    await page.getByRole("button", { name: "Light", exact: true }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "paper");

    // And back to dark
    await page.getByRole("button", { name: "Paper", exact: true }).click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  });

  test("workspace switching activates workspace 2", async ({ page, desk }) => {
    await desk.goto();

    // Click workspace 2
    await desk.switchWorkspace(2);

    // Workspace 2 button should have the active class
    const ws2 = page.getByTestId("workspace-button-2");
    await expect(ws2).toHaveClass(/bg-indigo-500/);

    // Workspace 1 button should not have the active class
    const ws1 = page.getByTestId("workspace-button-1");
    await expect(ws1).not.toHaveClass(/bg-indigo-500/);
  });

  test("workspace round-trip 1 -> 2 -> 3 -> 4 -> 1", async ({ page, desk }) => {
    await desk.goto();

    for (const n of [1, 2, 3, 4, 1] as const) {
      await desk.switchWorkspace(n);
      const btn = page.getByTestId(`workspace-button-${n}`);
      await expect(btn).toHaveClass(/bg-indigo-500/);
    }
  });

  test("command palette opens with Ctrl+K and closes with Escape", async ({
    page,
    desk,
  }) => {
    await desk.goto();

    // Palette should not be visible initially
    const paletteInput = page.getByPlaceholder("Type a command...");
    await expect(paletteInput).not.toBeVisible();

    // Open palette
    await desk.openCommandPalette();
    await expect(paletteInput).toBeVisible();

    // Close with Escape
    await page.keyboard.press("Escape");
    await expect(paletteInput).not.toBeVisible();
  });

  test("command palette filters results by search text", async ({
    page,
    desk,
  }) => {
    await desk.goto();

    // Open palette
    await desk.openCommandPalette();

    // All commands should be visible initially (scoped inside the palette dialog to avoid
    // strict mode violation with the "+ New Session" sidebar button)
    const paletteDialog = page.locator(".fixed.inset-0").filter({ has: page.getByPlaceholder("Type a command...") });
    await expect(paletteDialog.locator("button", { hasText: "New PTS Script" })).toBeVisible();
    await expect(paletteDialog.locator("button", { hasText: "Open Data Explorer" })).toBeVisible();

    // Type to filter
    const paletteInput = page.getByPlaceholder("Type a command...");
    await paletteInput.fill("workspace");

    // Should show workspace-related commands
    await expect(page.getByText("Switch to Workspace 1")).toBeVisible();
    await expect(page.getByText("Switch to Workspace 2")).toBeVisible();

    // Should NOT show unrelated commands
    await expect(page.getByText("Open Data Explorer")).not.toBeVisible();
  });

  test("keyboard shortcuts section is visible in settings", async ({
    page,
    desk,
  }) => {
    await desk.goto();
    await desk.switchSidebar("settings");

    // Heading should be visible
    await expect(page.getByText("Keyboard Shortcuts")).toBeVisible();

    // Individual shortcut bindings should be listed
    await expect(page.getByText("Command Palette")).toBeVisible();
    await expect(page.getByText("Toggle Agent Panel")).toBeVisible();
    await expect(page.getByText("Run Backtest")).toBeVisible();

    // Formatted key combos should be visible (e.g. "Ctrl + K")
    await expect(page.getByText("Ctrl + K")).toBeVisible();
  });

  test("sidebar mode switching sessions -> data -> settings -> sessions", async ({
    page,
    desk,
  }) => {
    await desk.goto();

    // Sidebar is collapsed by default — open it onto Sessions. The sessions panel
    // is headed "Scripts" (the old "Current Work" heading no longer exists).
    await desk.switchSidebar("sessions");
    await expect(page.getByRole("heading", { name: "Scripts" })).toBeVisible();

    // Switch to data
    await desk.switchSidebar("data");
    await expect(page.getByRole("heading", { name: "Data", exact: true })).toBeVisible();
    await expect(page.getByRole("heading", { name: "Scripts" })).not.toBeVisible();

    // Switch to settings
    await desk.switchSidebar("settings");
    await expect(
      page.getByRole("heading", { name: "Settings" }),
    ).toBeVisible();
    await expect(
      page.getByRole("heading", { name: "Data", exact: true }),
    ).not.toBeVisible();

    // Switch back to sessions
    await desk.switchSidebar("sessions");
    await expect(page.getByRole("heading", { name: "Scripts" })).toBeVisible();
    await expect(
      page.getByRole("heading", { name: "Settings" }),
    ).not.toBeVisible();
  });
});
