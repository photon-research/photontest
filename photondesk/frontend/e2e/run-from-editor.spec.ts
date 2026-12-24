import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";

// Proves the real key path for P0-1: with the cursor inside the CodeMirror
// source editor, pressing the bound Run shortcut (Ctrl+Shift+Enter) fires a run
// — even though CodeMirror's surface is contentEditable (which the global
// keyboard-shortcut guard skips). The binding lives in src/codemirror/runKeymap.ts.

test.describe("Run from inside the editor", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("Ctrl+Shift+Enter from the source editor starts a run", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "Run From Editor Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    // Switch to source mode and focus the CodeMirror editor surface
    await page.getByRole("button", { name: "Source" }).click();
    const editor = page.getByTestId("pts-source-editor");
    await expect(editor).toBeVisible({ timeout: 5000 });
    await editor.locator(".cm-content").click();

    // Fire Run from inside the editor — no run pills should exist yet
    await expect(page.locator("[data-run-id]")).toHaveCount(0);
    await page.keyboard.press("Control+Shift+Enter");

    // A new run pill should appear among the runs in Details
    await desk.openRunDetails();
    await expect(page.locator("[data-run-id]").first()).toBeVisible({ timeout: 60000 });
    await expect(page.locator("text=#1")).toBeVisible({ timeout: 60000 });
  });

  test("command-palette shortcut from the editor opens the palette", async ({ desk, api, page }) => {
    const session = await api.createSession({ name: "Palette From Editor Test" });
    await api.updateSession(session.id, {
      portfolio_config: SIMPLE_MOMENTUM,
      data_source: "demo_etf",
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);

    await page.getByRole("button", { name: "Source" }).click();
    const editor = page.getByTestId("pts-source-editor");
    await expect(editor).toBeVisible({ timeout: 5000 });
    await editor.locator(".cm-content").click();

    // Ctrl+K from inside the editor should open the command palette
    await page.keyboard.press("Control+k");
    await expect(page.getByPlaceholder(/type a command/i)).toBeVisible({ timeout: 5000 });
  });
});
