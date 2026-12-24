import { test, expect } from "./fixtures";

test.describe("Layout persistence", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("invalid persisted layout self-heals and still opens the starter script", async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.setItem("flexlayout:workspace-0", JSON.stringify({
        layout: {
          type: "row",
          children: [],
        },
      }));
    });

    await page.goto("/");
    await page.waitForLoadState("networkidle");

    await expect(page.locator(".flexlayout__tab_button_content", { hasText: "first_strategy" }).first()).toBeVisible();
    await expect(page.getByTestId("rts-run-test")).toBeVisible();
    await expect.poll(async () => {
      const raw = await page.evaluate(() => localStorage.getItem("flexlayout:workspace-0"));
      return raw ? JSON.parse(raw) : null;
    }).toMatchObject({
      layout: {
        type: "row",
      },
    });
  });

  test("returning user reopens the last working session after reload", async ({ api, desk, page, request }) => {
    const session = await api.createSession({ name: "Resume Me" });

    await page.goto("/");
    await page.waitForLoadState("networkidle");
    const resumeTab = page.locator(".flexlayout__tab_button_content", { hasText: "Resume Me" }).first();
    if (!(await resumeTab.isVisible().catch(() => false))) {
      await desk.openSessionFromSidebar(session.id);
    }
    await expect(resumeTab).toBeVisible({ timeout: 15000 });

    await expect.poll(async () => {
      const beforeReload = await request.get("/api/workspaces");
      expect(beforeReload.ok()).toBeTruthy();
      const savedWorkspaces = await beforeReload.json();
      return savedWorkspaces[0]?.layout_json ?? null;
    }, { timeout: 15000 }).not.toBeNull();

    await page.evaluate(() => {
      localStorage.removeItem("flexlayout:workspace-0");
    });

    await page.reload();
    await expect(resumeTab).toBeVisible({ timeout: 15000 });
    await expect(page.getByTestId("run-backtest")).toBeVisible({ timeout: 15000 });
  });
});
