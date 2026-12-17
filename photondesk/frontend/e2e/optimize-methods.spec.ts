import { test, expect, ApiHelper, SIMPLE_MOMENTUM } from "./fixtures";
import type { OptimizeMethod, OptimizeSpec } from "../src/types/optimize";

const METHODS: OptimizeMethod[] = ["grid", "random", "genetic", "bayesian"];

function optimizeSpec(method: OptimizeMethod): OptimizeSpec {
  return {
    params: [{ path: "engine.slippage_bps", values: [0, 10, 20] }],
    objective: "sharpe",
    direction: "max",
    method,
    overfit_gate: false,
    n_iter: method === "grid" ? undefined : 3,
    seed: 7,
    n_workers: 1,
    max_trials: 3,
  };
}

async function seedOptimizeSession(api: ApiHelper, name: string) {
  const session = await api.createSession({ name, workspace_id: 0 });
  await api.updateSession(session.id, {
    portfolio_config: { ...SIMPLE_MOMENTUM, name },
    data_source: "demo_etf",
    start_date: "2020-01-01",
    end_date: "2020-06-01",
  });
  return session;
}

test.describe("Optimize methods and experiment persistence", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  for (const method of METHODS) {
    test(`runs ${method} optimization through the real backend and records an experiment`, async ({ api }) => {
      test.skip(!engineAvailable, "photontest engine not available");

      const session = await seedOptimizeSession(api, `Optimize ${method}`);
      const created = await api.createOptimization(session.id, optimizeSpec(method));
      const opt = await api.waitForOptimization(session.id, created.id, 90000);

      expect(opt.status).toBe("completed");
      expect(opt.spec.method).toBe(method);
      expect(opt.total_trials).toBeGreaterThan(0);
      expect(opt.completed_trials).toBeGreaterThan(0);
      expect(opt.trial_summaries.length).toBeGreaterThan(0);
      expect(opt.best_run_id).toBeTruthy();

      const leaderboard = await api.listExperimentLeaderboard();
      expect(leaderboard.length).toBeGreaterThan(0);
      const recorded = leaderboard.find(
        (row) =>
          row.objective === "sharpe" &&
          typeof row.metrics?.Sharpe?.full === "number",
      );
      expect(recorded).toBeTruthy();
      expect(recorded?.metrics?.Sharpe?.oos ?? null).toBeNull();
    });
  }

  test("launches grid optimization from PhotonDesk and renders persisted trial results", async ({ desk, api, page }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await seedOptimizeSession(api, "Optimize UI Grid");

    await desk.goto();
    await desk.openSessionFromSidebar(session.id);
    await page.getByRole("button", { name: "Optimize", exact: true }).click();
    await expect(page.getByTestId("optimize-creator")).toBeVisible();
    await page.getByRole("button", { name: /Research \/ Optimize/i }).click();

    await page.getByRole("textbox", { name: "Parameter path" }).fill("engine.slippage_bps");
    await page.getByRole("textbox", { name: "Parameter values" }).fill("0, 10, 20");
    await page.getByRole("checkbox", { name: "Overfitting gate" }).uncheck();
    await page.getByRole("button", { name: "Start Optimization" }).click();

    await expect(page.getByTestId("optimize-tab")).toBeVisible({ timeout: 15000 });
    await expect(page.getByTestId("experiment-leaderboard")).toBeVisible({ timeout: 90000 });
    await expect(page.getByText("Best run:")).toBeVisible({ timeout: 90000 });
    await expect(page.getByText("Sharpe IS")).toBeVisible();
    await expect(page.getByText("Sharpe OOS")).toBeVisible();

    const leaderboard = await api.listExperimentLeaderboard();
    expect(leaderboard.length).toBeGreaterThan(0);
  });
});
