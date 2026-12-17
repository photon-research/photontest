import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, expect } from "./fixtures";

// Wave B polish: the results tab strip never crowds the export buttons, the
// Alone and missed tab pages a run's refused entries, and the editor says when
// the shown run used another version of the script.

const shots = process.env.TT_B_SHOTS ?? path.join(os.tmpdir(), "tt_b_shots");
test.use({ colorScheme: "dark" });

const backend = () => `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT}`;

function writeBars(dir: string): string {
  const lines = ["Date,Symbol,Open,High,Low,Close,Volume"];
  const day = new Date(Date.UTC(2024, 0, 1));
  for (let i = 0; i < 260; i += 1) {
    day.setUTCDate(day.getUTCDate() + (day.getUTCDay() === 5 ? 3 : 1));
    const date = day.toISOString().slice(0, 10);
    for (const [k, symbol] of ["AAA", "BBB", "CCC"].entries()) {
      const close = 100 + k * 10 + i * 0.1;
      lines.push(`${date},${symbol},${close},${close + 1},${close - 1},${close},10000`);
    }
  }
  const file = path.join(dir, "bars.csv");
  fs.writeFileSync(file, `${lines.join("\n")}\n`);
  return file;
}

test.describe("Wave B polish", () => {
  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("tab strip, refused entries and the run's script version", async ({ page, request }) => {
    test.setTimeout(650_000);
    fs.mkdirSync(shots, { recursive: true });
    const csv = writeBars(fs.mkdtempSync(path.join(os.tmpdir(), "tt-b-bars-")));
    const source = `Import:
    DataSource: CSV
    CSVFile: ${csv}
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    BarSize: Daily
    SaveAs: bars.rtd
Settings:
    DataFile: bars.rtd
    StartDate: 2024-01-02
    EndDate: Latest
    AccountSize: 100000
Strategy: OneAtATime
    Side: Long
    Quantity: 10
    QtyType: Shares
    MaxPositions: 1
    EntrySetup: 1
    ExitRule: BarsHeld >= 5
`;
    const run = await (await request.post(`${backend()}/api/rts/run`, {
      data: { source_text: source, mode: "test", origin: "agent", include_refused_entries: true },
    })).json();
    await expect.poll(async () => (await (await request.get(`${backend()}/api/rts/runs/${run.id}`)).json()).status,
      { timeout: 600_000 }).toBe("completed");
    const first = await (await request.get(`${backend()}/api/runs/${run.id}/refused-entries?limit=1`)).json();
    expect(first.total).toBeGreaterThan(100);

    // Refused entries, paged, on Alone and missed.
    await page.setViewportSize({ width: 1600, height: 1000 });
    await page.goto(`/?session=${run.session_id}&run=${run.id}&tab=alone`);
    const refused = page.getByTestId("refused-entries");
    await expect(refused).toContainText(`Refused entries: ${first.total.toLocaleString("en-US")}`, { timeout: 30_000 });
    await expect(page.getByTestId("refused-entries-range")).toHaveText(`1–100 of ${first.total.toLocaleString("en-US")}`);
    await expect(refused.getByRole("table")).toContainText("MaxPositions");
    await expect(refused.getByRole("table")).toContainText("Strategy OneAtATime");
    await refused.getByRole("button", { name: "Next" }).click();
    await expect(page.getByTestId("refused-entries-range")).toHaveText(new RegExp(`^101–\\d+ of ${first.total.toLocaleString("en-US")}$`));
    await page.screenshot({ path: path.join(shots, "refused-entries.png") });

    // The tab strip scrolls; Script and the Export menu keep their room.
    for (const width of [1600, 1100]) {
      await page.setViewportSize({ width, height: 1000 });
      const tabs = page.getByRole("tablist", { name: "Run results" });
      const buttons = page.getByTestId("results-export-buttons");
      await expect(buttons).toBeVisible();
      const t = (await tabs.boundingBox())!;
      const b = (await buttons.boundingBox())!;
      expect(t.x + t.width).toBeLessThanOrEqual(b.x + 1);
      for (const name of ["Script", "Export"]) {
        const box = (await buttons.getByRole("button", { name, exact: true }).boundingBox())!;
        expect(box.x + box.width).toBeLessThanOrEqual(width);
        expect(box.height).toBeLessThan(30); // one line, not wrapped
      }
      // Keyboard to the last tab: the strip scrolls it into view.
      await tabs.getByRole("tab", { name: "Overview" }).click();
      await page.keyboard.press("End");
      await expect(tabs.getByRole("tab", { name: "Alone and missed" })).toHaveAttribute("aria-selected", "true");
      await page.waitForTimeout(300);
      const selected = (await tabs.getByRole("tab", { name: "Alone and missed" }).boundingBox())!;
      expect(selected.x).toBeGreaterThanOrEqual(t.x - 1);
      expect(selected.x + selected.width).toBeLessThanOrEqual(t.x + t.width + 1);
      if (width === 1100) {
        expect(await tabs.evaluate((el) => el.scrollWidth > el.clientWidth)).toBe(true);
        await page.screenshot({ path: path.join(shots, `results-tabs-${width}.png`) });
      }
    }

    // Edit the script: the shown run used the older text; show it read-only.
    await page.setViewportSize({ width: 1600, height: 1000 });
    await expect(page.getByTestId("run-used-other-version")).toHaveCount(0);
    await page.getByTestId("rts-source-editor").locator(".cm-content").click();
    await page.keyboard.press("Control+End");
    await page.keyboard.type("// edited after the run");
    const bar = page.getByTestId("run-used-other-version");
    await expect(bar).toContainText("used a different version of this script");
    await page.screenshot({ path: path.join(shots, "run-used-other-version.png") });
    await bar.getByRole("button", { name: "Show that version" }).click();
    await expect(page.getByTestId("viewing-version")).toContainText(`run #${run.run_number}`);
    await expect(page.getByTestId("rts-source-editor")).not.toContainText("edited after the run");
    await page.screenshot({ path: path.join(shots, "run-version-shown.png") });
  });
});
