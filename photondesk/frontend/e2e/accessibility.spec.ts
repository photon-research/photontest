import AxeBuilder from "@axe-core/playwright";
import type { Page } from "@playwright/test";
import { expect, test } from "./fixtures";

const assertNoSeriousViolations = async (page: Page) => {
  const scan = await new AxeBuilder({ page })
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  const violations = scan.violations.filter(
    (violation) => violation.impact === "critical" || violation.impact === "serious",
  );
  expect(
    violations.map((violation) => ({
      id: violation.id,
      impact: violation.impact,
      description: violation.description,
      targets: violation.nodes.map((node) => node.target),
    })),
  ).toEqual([]);
};

test.describe("Primary WCAG 2.1 AA gate", () => {
  test.setTimeout(180_000);

  test("first-launch research workspace has no serious or critical violations", async ({
    api,
    desk,
    page,
  }) => {
    await api.cleanup();
    await desk.goto();
    await expect(page.locator('[data-kpi="CAGR"]')).toBeVisible({ timeout: 60_000 });
    await assertNoSeriousViolations(page);
  });
});
