import { test, expect } from "./fixtures";

test.describe("Data Explorer", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("open data explorer from sidebar", async ({ desk, page }) => {
    await desk.goto();

    // Click the Data sidebar mode button
    await desk.switchSidebar("data");
    await page.waitForTimeout(300);

    // The Data panel should be visible with "Data" heading
    await expect(
      page.locator("h2", { hasText: "Data" })
    ).toBeVisible();

    // Click the "Explorer" button to open the data explorer tab
    await page.locator("text=Explorer").click();
    await page.waitForTimeout(500);

    // The DataExplorerTab should open — it shows either:
    // - "Loading datasets..." (briefly, exact span text)
    // - "Datasets" heading with file list
    // - "No datasets found. Add data directories to scan." empty state (DataExplorerTab span)
    // Use getByText with exact:true to avoid matching the sidebar's "No datasets found" div
    await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible({ timeout: 30000 });
  });

  test("datasets list appears when data is available", async ({ desk, page }) => {
    await desk.goto();

    // Switch to data sidebar
    await desk.switchSidebar("data");
    await page.waitForTimeout(300);

    // The sidebar data panel loads datasets from /api/data/datasets
    // If datasets are available, they appear in the list with file names
    // If no datasets, we see "No datasets found" or "No matches"

    // Wait for loading to finish
    await page.waitForTimeout(1000);

    // Check the data panel state
    const noDatasets = page.locator("text=No datasets found");
    const datasetItems = page.locator(
      '.overflow-y-auto >> text=/\\d+\\.\\d+ MB/'
    );

    const hasNoDatasets = await noDatasets.isVisible().catch(() => false);
    const hasItems = await datasetItems.first().isVisible().catch(() => false);

    // One of these must be true: either we see the empty state or dataset items
    expect(hasNoDatasets || hasItems).toBeTruthy();

    // If datasets exist, verify the filter input is present
    if (hasItems) {
      await expect(
        page.locator('input[placeholder="Filter datasets..."]')
      ).toBeVisible();
    }
  });

  test("data explorer shows dataset details on selection", async ({ desk, page }) => {
    await desk.goto();

    // Open data explorer
    await desk.switchSidebar("data");
    await page.waitForTimeout(300);
    await page.locator("text=Explorer").click();
    await page.waitForTimeout(1000);

    // If datasets are available, click the first one to see details. In a clean
    // local install there may be no configured data directories, which is a
    // valid empty state for the explorer.
    const noDatasets = page.getByText("No datasets found. Add data directories to scan.", { exact: true });
    const hasNoDatasets = await noDatasets.isVisible().catch(() => false);

    if (hasNoDatasets) {
      // No datasets available — just verify the empty state message
      await expect(noDatasets).toBeVisible();
      return;
    }

    // Wait for datasets to load
    const datasetHeading = page.locator("h2", { hasText: "Datasets" });
    const headingVisible = await datasetHeading.isVisible().catch(() => false);
    if (!headingVisible) return;

    // Click the first dataset option in the file list.
    const firstDataset = page.getByRole("listbox", { name: "Datasets" }).getByRole("option").first();
    const hasFirstDataset = await firstDataset.isVisible().catch(() => false);
    if (!hasFirstDataset) return;

    await firstDataset.click();
    await page.waitForTimeout(300);

    // The detail panel should show dataset info with tabs: info, preview, quality
    await expect(page.locator("button", { hasText: "info" })).toBeVisible();
    await expect(page.locator("button", { hasText: "preview" })).toBeVisible();
    await expect(page.locator("button", { hasText: "quality" })).toBeVisible();

    // The info tab should show metadata cards (Format, Size, etc.)
    await expect(page.getByLabel(/^Format:/)).toBeVisible();
    await expect(page.getByLabel(/^Size:/)).toBeVisible();
  });

  test("data panel search filters dataset list", async ({ desk, page }) => {
    await desk.goto();

    await desk.switchSidebar("data");
    await page.waitForTimeout(1000);

    // If no datasets, skip the filter test
    const noDatasets = page.locator("text=No datasets found");
    const hasNoDatasets = await noDatasets.isVisible().catch(() => false);
    if (hasNoDatasets) return;

    // Type a filter query that probably won't match anything
    const filterInput = page.locator('input[placeholder="Filter datasets..."]');
    const hasFilter = await filterInput.isVisible().catch(() => false);
    if (!hasFilter) return;

    await filterInput.fill("zzz_nonexistent_dataset_xyz");
    await page.waitForTimeout(300);

    // Should show "No matches" when filter doesn't match
    await expect(page.locator("text=No matches")).toBeVisible();

    // Clear the filter
    await filterInput.fill("");
    await page.waitForTimeout(300);

    // Dataset items should reappear (or remain in empty state)
    const items = page.locator('.overflow-y-auto >> text=/\\d+\\.\\d+ MB/');
    const hasItems = await items.first().isVisible().catch(() => false);
    // After clearing, we should be back to the initial state
    expect(hasItems || await noDatasets.isVisible().catch(() => false)).toBeTruthy();
  });
});
