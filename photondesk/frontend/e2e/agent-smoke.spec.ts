import { test, expect, SIMPLE_MOMENTUM } from "./fixtures";

test.describe("Agent Panel", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("stays unavailable when the server capability is disabled", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Default", workspace_id: 0 });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await desk.openCommandPalette();

    // The e2e backend runs with the default embedded-agent setting (off). The
    // optional UI must not invent a local capability when the server says no.
    await expect(page.getByRole("button", { name: "Toggle Agent Panel" })).toHaveCount(0);
    await expect(page.getByTestId("agent-panel")).toHaveCount(0);
  });

  test("keeps one docked panel attached to the active portfolio test", async ({ desk, api, page }) => {
    // Exercise the ready branch without enabling a provider or making a real
    // model request. AppShell still talks to the real session API below.
    await page.route("**/api/sessions/agent/capability", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "ready",
          reason_code: "READY",
          provider: "test",
          model: "test-model",
        }),
      });
    });

    const alpha = await api.createSession({ name: "Alpha", workspace_id: 0 });
    const beta = await api.createSession({ name: "Beta", workspace_id: 0 });

    await api.updateSession(alpha.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });
    await api.updateSession(beta.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();

    const alphaSession = page.locator("[data-session-id]", { hasText: "Alpha" }).first();
    await expect(alphaSession).toBeVisible({ timeout: 15000 });
    await alphaSession.click();
    await page.waitForTimeout(500);

    await page.keyboard.press("Control+k");
    await page.getByRole("button", { name: "Toggle Agent Panel" }).click();
    const agentPanel = page.getByTestId("agent-panel");
    await expect(agentPanel).toHaveCount(1);
    await expect(agentPanel.getByText("Agent", { exact: true })).toBeVisible({ timeout: 10000 });
    await expect(agentPanel.getByText("Attached to Alpha")).toBeVisible({ timeout: 10000 });

    const betaSession = page.locator("[data-session-id]", { hasText: "Beta" }).first();
    await expect(betaSession).toBeVisible({ timeout: 15000 });
    await betaSession.click();
    await page.waitForTimeout(500);

    await expect(agentPanel.getByText("Attached to Beta")).toBeVisible({ timeout: 10000 });
  });
});
