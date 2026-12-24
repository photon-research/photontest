import { test, expect, ApiHelper } from "./fixtures";

// Phase 4 polish on the production build: C jumps to the run comparison with
// the newest row focused; a custom period, a pinned metric, XLSX export, chart
// export menus; saved comparisons rename; engine options come from the schema.

const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;

const pts = (maxPositions: number) => `Portfolio: Polish E2E
    Capital: 100000
    Data: demo_etf
    StartDate: 2020-01-01
    EndDate: 2021-06-01

Strategy: Momentum
    Side: Long
    EntrySetup: C > ma_20
    ExitRule: C < ma_20
    MaxPositions: ${maxPositions}
    Quantity: 20%
`;

test.describe("Phase 4 polish", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    engineAvailable = await new ApiHelper(request).isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("C, custom period, pin, XLSX, chart export, rename, engine options", async ({ desk, api, page, request }) => {
    test.skip(!engineAvailable, "photontest engine not available");
    test.setTimeout(240_000);
    await page.setViewportSize({ width: 1600, height: 1000 });

    const session = await api.createSession({ name: "Polish E2E" });
    for (const n of [3, 2]) {
      await request.put(`${backend}/api/sessions/${session.id}/source`, { data: { source_text: pts(n), source_format: "pts" } });
      expect((await api.startRun(session.id)).status).toBe("completed");
    }

    await desk.goto();
    await expect(page.getByTitle("Scripts", { exact: true })).toBeVisible();
    await desk.openSessionFromSidebar(session.id);
    await expect(page.getByRole("tablist", { name: "Run results" })).toBeVisible();
    await expect(page.getByRole("tab", { name: "Overview" })).toHaveAttribute("aria-selected", "true");

    // C: the Runs workbench, newest run focused.
    await page.locator("body").click({ position: { x: 800, y: 990 } });
    await page.keyboard.press("c");
    await expect(page.getByRole("tab", { name: "Runs" })).toHaveAttribute("aria-selected", "true");
    const stats = page.getByRole("grid", { name: "Run comparison statistics" });
    await page.getByRole("checkbox", { name: "Compare run 1" }).check();
    await expect(stats.locator("tbody tr")).toHaveCount(2, { timeout: 30_000 });

    // Custom period: the engine recomputes for the window.
    await page.getByRole("radio", { name: "Custom" }).click();
    await page.getByLabel("Custom period start").fill("2020-06-01");
    await page.getByLabel("Custom period end").fill("2020-12-31");
    await expect(stats.locator("td").filter({ hasText: "2020-06-01 → 2020-12-31" }).first()).toBeVisible({ timeout: 30_000 });

    // Pin Sharpe: it becomes the first metric column.
    await page.getByRole("button", { name: "Pin Sharpe" }).click();
    await expect(stats.locator("thead th").nth(3)).toContainText("Sharpe");
    await expect(page.getByRole("button", { name: "Unpin Sharpe" })).toBeVisible();

    // XLSX export of the table.
    await page.getByTestId("workbench").getByRole("button", { name: "Export", exact: true }).click();
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("menuitem", { name: "Table (XLSX)" }).click(),
    ]);
    expect(download.suggestedFilename()).toBe("comparison-custom.xlsx");
    const stream = await download.createReadStream();
    const chunks: Buffer[] = [];
    for await (const chunk of stream) chunks.push(chunk as Buffer);
    const bytes = Buffer.concat(chunks);
    expect(bytes.subarray(0, 2).toString()).toBe("PK");
    expect(bytes.includes(Buffer.from("xl/worksheets/sheet1.xml"))).toBe(true);

    // Every chart has the export menu; the equity chart saves its data as CSV.
    const equityPanel = page.getByTestId("workbench-equity").locator("xpath=ancestor::section[1]");
    await equityPanel.getByRole("button", { name: "Export chart" }).click();
    const [csv] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("menuitem", { name: "Save data CSV" }).click(),
    ]);
    expect(csv.suggestedFilename()).toMatch(/\.csv$/);

    // Save the comparison, then rename it.
    await page.getByRole("button", { name: /Save current/ }).click();
    await page.getByLabel("Comparison name").fill("first name");
    await page.keyboard.press("Enter");
    await page.getByRole("button", { name: "Load saved comparison first name" }).hover();
    await page.getByRole("button", { name: "Rename saved comparison first name" }).click();
    await page.getByLabel("New name for first name").fill("renamed");
    await page.keyboard.press("Enter");
    await expect(page.getByRole("button", { name: "Load saved comparison renamed" })).toBeVisible();
    const comparisons = await (await request.get(`${backend}/api/comparisons?session_id=${session.id}`)).json();
    expect(comparisons.map((c: { name: string }) => c.name)).toEqual(["renamed"]);

    // Engine options come from the engine schema; the no-op return_portfolio is hidden.
    const showEditor = page.getByRole("button", { name: "Show editor" });
    if (await showEditor.isVisible()) await showEditor.click();
    await page.getByRole("button", { name: "Engine options" }).click();
    await expect(page.getByText("allocator_mode", { exact: true })).toBeVisible();
    await page.getByRole("searchbox").or(page.getByPlaceholder(/search/i)).first().fill("return_portfolio");
    await expect(page.getByText("return_portfolio", { exact: true })).toHaveCount(0);
  });
});
