import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test, expect } from "./fixtures";

// The Test of a script: the five robustness answers, the Signal report, and days set aside and opened.
// Set REPORT_SHOTS=<dir> to save screenshots.
const shots = process.env.REPORT_SHOTS;
const backend = `http://127.0.0.1:${process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ?? "3210"}`;

/** Days set aside stay for good, by a script's rules: each run of this test has rules of its own. */
const script = (own: string) => `Import:
    DataSource: CSV
    CSVFile: daily.csv
    CSVFields: Date,Symbol,Open,High,Low,Close,Volume
    SaveAs: daily.rtd
Settings:
    DataFile: daily.rtd
    AccountSize: 100000
Data:
    ${own}: MA(C, 10)
    Fast: ${own}
Strategy: Trend
    Side: Long
    EntrySetup: C > Fast
    ExitRule: C < Fast
    QtyType: Percent
    Quantity: 40
    MaxPositions: 2
    Commission: 0.01 * Shares
`;

function daily(): string {
  const rows = ["Date,Symbol,Open,High,Low,Close,Volume"];
  for (const [symbol, phase] of [["AAA", 0], ["BBB", 2], ["SPY", 4]] as const) {
    for (let t = Date.UTC(2021, 0, 4), i = 0; t <= Date.UTC(2024, 11, 31); t += 86_400_000, i += 1) {
      if ([0, 6].includes(new Date(t).getUTCDay())) continue;
      const c = 100 + i * 0.03 + 8 * Math.sin(i / 17 + phase) + 2 * Math.sin(i / 3 + phase);
      rows.push([new Date(t).toISOString().slice(0, 10), symbol, c, c + 1, c - 1, c, 1000].join(","));
    }
  }
  return rows.join("\n");
}

test.describe("Script reports", () => {
  test("the answers, a signal, and days set aside", async ({ api, page, request }) => {
    test.setTimeout(300_000);
    await page.setViewportSize({ width: 1600, height: 1000 });
    await api.cleanup();
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "photondesk-reports-"));
    fs.writeFileSync(path.join(folder, "daily.csv"), daily());
    fs.writeFileSync(path.join(folder, "book.rts"), script(`Own${Date.now()}`));
    await request.post(`${backend}/api/library/roots`, { data: { path: folder, label: "Reports E2E" } });
    const run = await (await request.post(`${backend}/api/rts/run`, { data: { path: path.join(folder, "book.rts"), mode: "test", origin: "agent" } })).json();
    await expect.poll(async () => (await (await request.get(`${backend}/api/rts/runs/${run.id}`)).json()).status, { timeout: 60_000 }).toBe("completed");
    await page.goto(`/?session=${run.session_id}&run=${run.id}`);
    const line = page.getByTestId("honesty-line");
    await expect(line).toContainText("tries of this script: at least", { timeout: 60_000 });
    await expect(line).toContainText("days set aside: none");

    // Robustness: a line and Start, then each answer when it is ready.
    await page.getByTestId("rts-robustness").click();
    await expect(page.getByText(/Questions about this run/)).toBeVisible();
    await page.getByRole("button", { name: "Start", exact: true }).click();
    for (const id of ["best_trades", "resamples", "market", "timing", "money", "costs", "settings"]) {
      await expect(page.getByTestId(`answer-${id}`)).toBeVisible({ timeout: 200_000 });
    }
    await expect(page.getByRole("button", { name: "Run again" })).toBeVisible({ timeout: 30_000 });
    if (shots) await page.screenshot({ path: path.join(shots, "robust.png") });
    // The report belongs to the run: it is there after a reload, under the same link.
    await page.reload();
    await expect(page.getByTestId("answer-settings")).toBeVisible({ timeout: 30_000 });

    // Signal: another formula of the script.
    await page.getByTestId("rts-signal").click();
    await page.getByLabel("Formula").selectOption("Fast");
    await page.getByRole("button", { name: "Start", exact: true }).click();
    await expect(page.getByTestId("answer-data")).toBeVisible({ timeout: 60_000 });
    await expect(page.getByTestId("signal-page")).toContainText("Fast:");

    // Set the last year aside, test without it, then open it with a reason.
    await page.getByRole("button", { name: "Set aside the last 12 months" }).click();
    await page.getByRole("button", { name: /^Set aside from/ }).click();
    await expect(line).toContainText("Already viewed");
    await page.getByTestId("rts-run-test").click();
    await expect(line).toContainText("Open them", { timeout: 60_000 });
    await expect(line).not.toContainText("Already viewed");
    await page.getByRole("button", { name: "Open them" }).click();
    await page.getByLabel("Why open them now?").fill("final check");
    await page.getByRole("button", { name: "Open and Test" }).click();
    await expect(page.getByText("Run 3", { exact: true }).first()).toBeVisible({ timeout: 60_000 });
    await expect(line).toContainText("Already viewed");
    await page.getByRole("tab", { name: "Runs", exact: true }).click();
    await expect(page.getByRole("img", { name: /this run shows days set aside/ })).toHaveCount(2);
  });
});
