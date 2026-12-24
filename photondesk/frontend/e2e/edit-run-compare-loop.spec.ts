import { test, expect, ApiHelper } from "./fixtures";

// The edit -> run -> compare loop on the production build. One edit, one key,
// and Runs has the new run next to the previous version, with what changed one click away; any past version reopens
// read-only and can be restored; a comparison saves under a name.

const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;

const pts = (maxPositions: number) => `Portfolio: Loop E2E
    Capital: 100000
    Data: demo_etf
    StartDate: 2020-01-01
    EndDate: 2020-06-01

Strategy: Momentum
    Side: Long
    # the line the owner is tuning
    EntrySetup: C > ma_20
    ExitRule: C < ma_20
    MaxPositions: ${maxPositions}
    Quantity: 20%
`;

test.describe("Edit, run, compare loop", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    engineAvailable = await new ApiHelper(request).isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("one key runs, and Runs holds both versions; scripts diff, reopen, restore; comparisons save", async ({ desk, api, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1600, height: 1000 });

    const session = await api.createSession({ name: "Loop E2E" });
    const put = await request.put(`${backend}/api/sessions/${session.id}/source`, {
      data: { source_text: pts(3), source_format: "pts" },
    });
    expect((await put.json()).source_sync_status).toBe("synced");
    const first = await api.startRun(session.id);
    expect(first.status).toBe("completed");

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await page.getByRole("button", { name: "Source", exact: true }).click();
    const editor = page.getByTestId("pts-source-editor");
    await expect(editor.locator(".cm-content")).toContainText("MaxPositions: 3");

    // One edit, one key.
    await editor.locator(".cm-content").click();
    await page.keyboard.press("Control+a");
    await page.keyboard.insertText(pts(2));
    await page.keyboard.press("Control+Shift+Enter");

    // Its results show beside the script. Runs has it next to the previous
    // version, which is the baseline, without scrolling.
    await expect(page.getByText("Run 2", { exact: true }).first()).toBeVisible({ timeout: 120_000 });
    await page.getByRole("tab", { name: "Runs", exact: true }).click();
    const stats = page.getByRole("grid", { name: "Run comparison statistics" });
    await expect(stats.locator("tbody tr")).toHaveCount(2, { timeout: 120_000 });
    const box = await stats.boundingBox();
    expect(box).not.toBeNull();
    expect(box!.y + box!.height).toBeLessThan(1000);
    expect(await page.evaluate(() => window.scrollY)).toBe(0);
    await expect(stats.locator("td").filter({ hasText: /^baseline$/ })).toHaveCount(1);

    // What changed: the settings and the script, from the baseline.
    const changed = page.getByRole("button", { name: "What changed in run 2 since the baseline" });
    await expect(changed).toContainText("max_positions 2");
    await changed.click();
    const dialog = page.getByTestId("source-diff-dialog");
    await expect(dialog.locator('[data-op="del"]')).toHaveText(/MaxPositions: 3/);
    await expect(dialog.locator('[data-op="add"]')).toHaveText(/MaxPositions: 2/);
    await expect(dialog).toContainText("strategies[Momentum].max_positions");
    await page.keyboard.press("Escape");
    await expect(dialog).toHaveCount(0);

    // Reopen run #1's exact script (comment included), read-only.
    const history = page.getByRole("list", { name: "Runs of this portfolio" });
    await history.locator("li[data-run-id]").last().hover();
    await page.getByRole("button", { name: "Open the script of run 1" }).click();
    await expect(page.getByTestId("viewing-version")).toContainText("run #1");
    await expect(editor.locator(".cm-content")).toContainText("MaxPositions: 3");
    await expect(editor.locator(".cm-content")).toContainText("# the line the owner is tuning");
    await expect(editor.locator(".cm-content")).toHaveAttribute("contenteditable", "false");

    // Restore it: the portfolio's script and settings are run #1's again.
    await page.getByRole("button", { name: "Restore this version" }).click();
    await page.getByRole("dialog").getByRole("button", { name: "Restore", exact: true }).click();
    await expect(page.getByText(/Restored the version of run #1/)).toBeVisible();
    await expect(editor.locator(".cm-content")).toContainText("MaxPositions: 3");
    const restored = await (await request.get(`${backend}/api/sessions/${session.id}`)).json();
    expect(restored.source_text).toBe(pts(3));
    expect(restored.portfolio_config.strategies[0].max_positions).toBe(3);

    // Save the comparison under a name, change the selection, restore it.
    await page.getByRole("button", { name: /Save current/ }).click();
    await page.getByLabel("Comparison name").fill("max positions 2 vs 3");
    await page.keyboard.press("Enter");
    const saved = page.getByRole("button", { name: "Load saved comparison max positions 2 vs 3" });
    await expect(saved).toBeVisible();
    await page.getByRole("checkbox", { name: "Compare run 1" }).uncheck();
    await expect(stats.locator("tbody tr")).toHaveCount(1, { timeout: 20_000 });
    await saved.click();
    await expect(stats.locator("tbody tr")).toHaveCount(2, { timeout: 20_000 });
    await expect(stats.locator("td").filter({ hasText: /^baseline$/ })).toHaveCount(1);
    const comparisons = await (await request.get(`${backend}/api/comparisons?session_id=${session.id}`)).json();
    expect(comparisons.map((c: { name: string }) => c.name)).toEqual(["max positions 2 vs 3"]);
  });
});
