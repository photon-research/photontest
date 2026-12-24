import type { Page } from "@playwright/test";
import { test, expect } from "./fixtures";

const LIBRARY_LOAD_TIMEOUT = 30_000;

/** The first root may be the user's own scripts folder; these tests open a built-in example. */
async function openBuiltInExamples(desk: { switchSidebar: (mode: "library") => Promise<void> }, page: Page) {
  await desk.switchSidebar("library");
  await page.getByRole("combobox").filter({ hasText: "Built-in Examples" }).selectOption("builtin");
}

test.describe("Library Browser", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("library panel loads with built-in root", async ({ desk, page }) => {
    await desk.goto();
    await desk.switchSidebar("library");
    await expect(page.getByRole("heading", { name: "Library" })).toBeVisible();
    // Tree nodes carry data-library-path; wait for at least one to appear
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: LIBRARY_LOAD_TIMEOUT });
  });

  test("tree shows files from built-in examples", async ({ desk, page, api }) => {
    const roots = await api.listLibraryRoots();
    const builtin = roots.find((r: any) => r.builtin);
    expect(builtin).toBeTruthy();

    await desk.goto();
    await openBuiltInExamples(desk, page);
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: LIBRARY_LOAD_TIMEOUT });

    // At least one .py file node should be visible (dirs are auto-collapsed,
    // but top-level .py files like qqq_rsi_meanrev.py should be there)
    const fileNodes = page.locator('[data-library-path$=".py"]');
    await expect(fileNodes.first()).toBeVisible({ timeout: 10_000 });
  });

  test("clicking a file shows preview with Open button", async ({ desk, page }) => {
    await desk.goto();
    await openBuiltInExamples(desk, page);
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: LIBRARY_LOAD_TIMEOUT });

    // Click first .py file (top-level, visible without expanding dirs)
    const firstFile = page.locator('[data-library-path$=".py"]').first();
    await firstFile.click();
    await expect(page.getByText("Open as Session")).toBeVisible({ timeout: 5_000 });
  });

  test("Open as Session button creates a session", async ({ desk, page, api }) => {
    await desk.goto();
    await openBuiltInExamples(desk, page);
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: LIBRARY_LOAD_TIMEOUT });

    const firstFile = page.locator('[data-library-path$=".py"]').first();
    await firstFile.click();
    const openBtn = page.getByText("Open as Session");
    await expect(openBtn).toBeVisible({ timeout: 5_000 });

    // Click "Open as Session" and wait for the POST /api/sessions response
    const [sessionResp] = await Promise.all([
      page.waitForResponse((r) => r.url().includes("/api/sessions") && r.request().method() === "POST", { timeout: 15_000 }),
      openBtn.click(),
    ]);
    expect(sessionResp.ok()).toBeTruthy();
    const created = await sessionResp.json();
    expect(created.id).toBeTruthy();

    // Verify the session was persisted with library tags
    const sessions = await api.listSessions();
    const libSession = sessions.find((s: any) => s.id === created.id);
    expect(libSession).toBeTruthy();
    expect(libSession.tags).toContain("from-library");
  });

  test("Browse Library from new menu switches to library mode", async ({ desk, page }) => {
    await desk.goto();
    await page.getByRole("button", { name: "+ New", exact: true }).click();
    await page.getByText("Browse Library").click();
    await expect(page.getByRole("heading", { name: "Library" })).toBeVisible();
    await expect(page.locator("[data-library-path]").first()).toBeVisible({ timeout: LIBRARY_LOAD_TIMEOUT });
  });
});
