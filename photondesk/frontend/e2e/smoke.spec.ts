import { test, expect, ApiHelper } from "./fixtures";

const backendPort =
  process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ??
  process.env.PHOTONDESK_BACKEND_PORT ??
  "3210";

test.describe("PhotonDesk Smoke Tests", () => {
  test.beforeEach(async ({ request }) => {
    const api = new ApiHelper(request);
    await api.cleanup();
  });

  test("app loads into a usable portfolio test", async ({ page }) => {
    await page.goto("/");

    // The first-launch demo session ("MomentumDemo") is seeded + opened as a
    // FlexLayout tab. The session name is incidental — what proves "usable" is that
    // the session editor (mode toggle + Run control) mounted and nothing is still
    // loading. ("Current Work" used to be a session-name/heading anchor here but no
    // longer exists in the UI; the sidebar that listed it is collapsed by default.)
    await expect(
      page.locator(".flexlayout__tab_button_content", { hasText: "MomentumDemo" }).first(),
    ).toBeVisible({ timeout: 30000 });
    await expect(page.getByTestId("run-backtest")).toBeVisible();
    await expect(page.getByRole("button", { name: "Guided" })).toBeVisible();
    await expect(page.getByRole("button", { name: "Source" })).toBeVisible();
    await expect(page.getByText("Loading session...")).toHaveCount(0);
  });

  test("health endpoint responds", async ({ request }) => {
    const resp = await request.get(`http://127.0.0.1:${backendPort}/api/health`);
    expect(resp.ok()).toBeTruthy();
    const body = await resp.json();
    expect(body.status).toBe("ok");
  });

  test("activity bar has 3 mode buttons and 4 workspace buttons", async ({ page }) => {
    await page.goto("/");

    // 3 sidebar mode buttons
    await expect(page.getByTitle("Scripts", { exact: true })).toBeVisible();
    await expect(page.getByTitle("Data", { exact: true })).toBeVisible();
    await expect(page.getByTitle("Settings", { exact: true })).toBeVisible();

    // 4 workspace buttons (numbered 1-4)
    await expect(page.getByText("1", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("2", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("3", { exact: true }).first()).toBeVisible();
    await expect(page.getByText("4", { exact: true }).first()).toBeVisible();
  });
});
