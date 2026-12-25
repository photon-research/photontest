import { test as base, expect, type Page, type APIRequestContext } from "@playwright/test";
import type { OptimizeSpec } from "../src/types/optimize";

const backendPort =
  process.env.PHOTONDESK_PLAYWRIGHT_BACKEND_PORT ??
  process.env.PHOTONDESK_BACKEND_PORT ??
  "3210";
const backendBaseUrl = `http://127.0.0.1:${backendPort}`;
const DEFAULT_WORKSPACES = Array.from({ length: 4 }, (_, workspace_id) => ({
  workspace_id,
  name: `Workspace ${workspace_id + 1}`,
  layout_json: null,
}));

// API helper for seeding test data
export class ApiHelper {
  constructor(private request: APIRequestContext) {}

  async createSession(data: { name?: string; workspace_id?: number } = {}): Promise<any> {
    try {
      const resp = await this.request.post(`${backendBaseUrl}/api/sessions`, { data });
      expect(resp.ok()).toBeTruthy();
      return resp.json();
    } catch (error) {
      // A Windows keep-alive reset can lose the response after SQLite committed
      // the test seed. Reconcile by its per-test unique name before retrying the
      // mutation, otherwise a blind POST retry can create a duplicate session.
      if (!data.name) {
        throw error;
      }
      const workspaceId = data.workspace_id ?? 0;
      for (let attempt = 0; attempt < 4; attempt += 1) {
        await new Promise((resolve) => setTimeout(resolve, 250));
        try {
          const sessions = await this.listSessions();
          const committed = sessions.find(
            (session) => session.name === data.name && session.workspace_id === workspaceId,
          );
          if (committed) {
            return committed;
          }
        } catch {
          // The recovery read can hit the same short-lived transport reset.
        }
      }
      const retry = await this.request.post(`${backendBaseUrl}/api/sessions`, { data });
      expect(retry.ok()).toBeTruthy();
      return retry.json();
    }
  }

  async deleteSession(id: string): Promise<void> {
    await this.request.delete(`${backendBaseUrl}/api/sessions/${id}`);
  }

  async listSessions(): Promise<any[]> {
    const resp = await this.request.get(`${backendBaseUrl}/api/sessions`);
    return resp.json();
  }

  async waitForRunQueueToDrain(timeoutMs = 30000): Promise<void> {
    const startedAt = Date.now();
    while (Date.now() - startedAt < timeoutMs) {
      try {
        const resp = await this.request.get(`${backendBaseUrl}/api/runs/queue`);
        if (resp.ok()) {
          const runs = await resp.json();
          if (Array.isArray(runs) && runs.length === 0) {
            return;
          }
        }
      } catch {
        // A long browser partition can briefly reset a keep-alive socket while
        // the local server is still healthy. Treat that like a non-ready poll;
        // the enclosing timeout remains the authoritative failure boundary.
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
  }

  async resetWorkspaces(): Promise<void> {
    const resp = await this.request.put(`${backendBaseUrl}/api/workspaces`, {
      data: DEFAULT_WORKSPACES,
    });
    expect(resp.ok()).toBeTruthy();
  }

  async updateSession(id: string, data: Record<string, unknown>): Promise<any> {
    const resp = await this.request.put(`${backendBaseUrl}/api/sessions/${id}`, { data });
    return resp.json();
  }

  /** Start a run (a new one, also when nothing changed) and wait for its persisted terminal state. */
  async startRun(sessionId: string, timeoutMs = 60000): Promise<any> {
    const resp = await this.request.post(`${backendBaseUrl}/api/sessions/${sessionId}/run`, { data: { rerun: true } });
    expect(resp.ok()).toBeTruthy();
    const started = await resp.json();
    const runId = started.id;
    expect(typeof runId).toBe("string");

    const startedAt = Date.now();
    let lastRequestError: unknown;
    while (Date.now() - startedAt < timeoutMs) {
      try {
        const statusResponse = await this.request.get(
          `${backendBaseUrl}/api/sessions/${sessionId}/runs/${runId}`,
        );
        expect(statusResponse.ok()).toBeTruthy();
        const run = await statusResponse.json();
        if (["completed", "failed", "cancelled", "orphaned"].includes(run.status)) {
          return run;
        }
        lastRequestError = undefined;
      } catch (error) {
        lastRequestError = error;
      }
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    const suffix = lastRequestError ? `; last request error: ${String(lastRequestError)}` : "";
    throw new Error(`Timed out waiting for run ${runId}${suffix}`);
  }

  async createOptimization(sessionId: string, spec: OptimizeSpec): Promise<any> {
    const resp = await this.request.post(`${backendBaseUrl}/api/sessions/${sessionId}/optimizations`, {
      data: { spec },
    });
    expect(resp.ok()).toBeTruthy();
    return resp.json();
  }

  async getOptimization(sessionId: string, optimizationId: string): Promise<any> {
    const resp = await this.request.get(
      `${backendBaseUrl}/api/sessions/${sessionId}/optimizations/${optimizationId}`,
    );
    expect(resp.ok()).toBeTruthy();
    return resp.json();
  }

  async waitForOptimization(sessionId: string, optimizationId: string, timeoutMs = 60000): Promise<any> {
    const startedAt = Date.now();
    let lastRequestError: unknown;
    while (Date.now() - startedAt < timeoutMs) {
      try {
        const opt = await this.getOptimization(sessionId, optimizationId);
        if (["completed", "failed", "cancelled"].includes(opt.status)) {
          return opt;
        }
        lastRequestError = undefined;
      } catch (error) {
        // A busy local backend can reset one polling connection while the
        // optimization worker holds the CPU. Retry within the original bounded
        // deadline; terminal application states are still returned and asserted.
        lastRequestError = error;
      }
      await new Promise((resolve) => setTimeout(resolve, 500));
    }
    const suffix = lastRequestError ? `; last request error: ${String(lastRequestError)}` : "";
    throw new Error(`Timed out waiting for optimization ${optimizationId}${suffix}`);
  }

  async listExperimentLeaderboard(sortBy = "dsr"): Promise<any[]> {
    const resp = await this.request.get(
      `${backendBaseUrl}/api/experiments?sort_by=${encodeURIComponent(sortBy)}`,
    );
    expect(resp.ok()).toBeTruthy();
    return resp.json();
  }

  async listRecentRuns(): Promise<any[]> {
    const resp = await this.request.get(`${backendBaseUrl}/api/runs`);
    // X12: /api/runs returns an {items,total} envelope.
    const body = await resp.json();
    return body.items;
  }

  async isEngineAvailable(): Promise<boolean> {
    // Create a temp session and try to validate it
    try {
      const session = await this.createSession({ name: "__engine_check" });
      // Update with minimal config
      await this.updateSession(session.id, {
        portfolio_config: {
          name: "check",
          strategies: [
            {
              name: "s",
              entry_setup: "True",
              exit_rule: "bars_held > 1",
              side: "long",
              max_positions: 1,
              qty_type: "percent",
              quantity: 1,
            },
          ],
          initial_capital: 100000,
        },
        data_source: "demo_etf",
        start_date: "2020-01-01",
        end_date: "2020-06-01",
      });
      const resp = await this.request.post(`${backendBaseUrl}/api/sessions/${session.id}/validate`);
      const valid = await resp.json();
      await this.deleteSession(session.id);
      return valid?.valid === true || resp.ok();
    } catch {
      return false;
    }
  }

  async listLibraryRoots(): Promise<any[]> {
    const resp = await this.request.get(`${backendBaseUrl}/api/library/roots`);
    return resp.json();
  }

  async browseLibraryRoot(rootId: string): Promise<any> {
    const resp = await this.request.get(`${backendBaseUrl}/api/library/browse/${rootId}`);
    return resp.json();
  }

  async cleanup(): Promise<void> {
    await this.waitForRunQueueToDrain();
    const sessions = await this.listSessions();
    for (const s of sessions) {
      await this.deleteSession(s.id);
    }
    await this.resetWorkspaces();
  }
}

// Page object for common operations
export class DeskPage {
  constructor(private page: Page) {}

  /**
   * Navigate to the app and wait until it has loaded into a *usable* session.
   *
   * Readiness is anchored on stable, session-name-agnostic, sidebar-state-agnostic
   * signals: a session tab is present in the FlexLayout tabset AND the session
   * editor toolbar's Run control has mounted AND nothing is still "Loading
   * session...". The old anchor ("Current Work") was a stale session-name/heading
   * that no longer exists in the UI, and the sidebar (where the session list lives)
   * is now collapsed by default — so neither is a reliable readiness signal.
   *
   * On a fresh e2e backend the app opens the starter script; when a spec pre-creates its own session via the API, the
   * app opens that one instead. This check works for both without assuming a name.
   *
   * After readiness, expose the Sessions sidebar. The product still starts with
   * the sidebar collapsed; the e2e helper opens it so specs have a stable
   * navigation surface for session rows and bulk actions.
  */
  async goto() {
    let navigated = false;
    let lastNavigationError: unknown;
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        await this.page.goto("/", { waitUntil: "domcontentloaded" });
        navigated = true;
        break;
      } catch (error) {
        lastNavigationError = error;
        const message = error instanceof Error ? error.message : String(error);
        if (!/ERR_(?:CONNECTION_FAILED|CONNECTION_RESET|CONNECTION_REFUSED)/.test(message)) {
          throw error;
        }
        await this.page.waitForTimeout(500);
      }
    }
    if (!navigated) {
      throw lastNavigationError;
    }
    // A session tab must be present in the FlexLayout tabset (app opened a session).
    const sessionTab = this.page.locator(".flexlayout__tab_button_content").first();
    await expect(sessionTab).toBeVisible({ timeout: 60000 });
    // A prior journey may have left Data, Recent Runs, or Live Trading as the
    // main surface even though the session tab is still present. Activate the
    // known session explicitly before asserting editor readiness.
    await sessionTab.click();
    // The session editor toolbar must have mounted (proves a usable session, not a
    // spinner). The Run control reads "Run" (lucide Play icon) or "Running...".
    await expect(
      this.page
        .getByTestId("run-backtest")
        .or(this.page.getByTestId("rts-run-test")) // the first-launch script
        .or(this.page.getByRole("button", { name: "Running..." }))
        .filter({ visible: true }) // another open tab keeps its button in the page, hidden
        .first(),
    ).toBeVisible({ timeout: 60000 });
    await this.openSidebar("sessions");
  }

  /**
   * Open the sidebar onto the given mode. The sidebar is collapsed by default, so
   * any spec that needs the session list (data-session-id rows), data files, the
   * library, or settings must open it first. Clicking an activity-bar button both
   * switches the mode and expands the panel.
   */
  async openSidebar(mode: "sessions" | "data" | "settings" | "library" = "sessions") {
    const titles: Record<string, string> = {
      sessions: "Scripts",
      library: "Library",
      data: "Data",
      settings: "Settings",
    };
    const panelHeading = this.page.getByRole("heading", { name: titles[mode], exact: true });
    if (await panelHeading.isVisible().catch(() => false)) {
      return;
    }
    await this.page.click(`button[title="${titles[mode]}"]`);
    await expect(panelHeading).toBeVisible({ timeout: 15000 });
  }

  /**
   * Open a session from the (collapsed-by-default) sidebar session list. Ensures
   * the Sessions sidebar is open, then clicks the row, then waits for the editor.
   */
  async openSessionFromSidebar(sessionId: string) {
    await this.openSidebar("sessions");
    const row = this.page.locator(`[data-session-id="${sessionId}"]`);
    await expect(row).toBeVisible({ timeout: 15000 });
    await row.click();
    await expect(this.page.getByText("Loading session...")).toHaveCount(0, {
      timeout: 15000,
    });
  }

  async createSession() {
    await this.openSidebar("sessions");
    await this.page.getByRole("button", { name: "+ New" }).click();
    await this.page.getByText("Blank PTS Script").click();
    await this.page.waitForTimeout(300);
  }

  async switchSidebar(mode: "sessions" | "data" | "settings" | "library") {
    await this.openSidebar(mode);
  }

  /** Open the run's Details: the other runs, notes, script, data and log of a result. */
  async openRunDetails() {
    const toggle = this.page.getByTestId("run-details-toggle");
    await expect(toggle).toBeVisible({ timeout: 60000 });
    if ((await toggle.getAttribute("aria-expanded")) === "false") await toggle.click();
  }

  async switchWorkspace(n: 1 | 2 | 3 | 4) {
    const button = this.page.getByTestId(`workspace-button-${n}`);
    await button.click();
    await expect(button).toHaveClass(/bg-indigo-500/, { timeout: 15000 });
  }

  async openCommandPalette() {
    await this.page.keyboard.press("Control+k");
    await this.page.waitForTimeout(200);
  }

  async getSessionCount(): Promise<number> {
    return this.page.locator("[data-session-id]").count();
  }
}

// Canned configs.
//
// Entry/exit expressions use the engine's canonical indicator-variable convention
// (ma_N, rsi_N, …) — the SAME convention the seeded first-launch "Momentum Demo"
// and the strategy-library examples use. The earlier "C > Ref(C, -20)" form is NOT
// supported by the advanced-fast engine path PhotonDesk runs on: that path compiles
// the entry/exit matrices via compile_static, where `ref` is unknown and the run
// fails with `ExpressionError: Unknown function 'ref'` — so no metrics/[data-kpi]
// ever render. `C > ma_20` / `C < ma_20` is the proven, run-to-completion form.
export const SIMPLE_MOMENTUM = {
  name: "Simple Momentum",
  strategies: [
    {
      name: "mom",
      entry_setup: "C > ma_20",
      exit_rule: "C < ma_20",
      side: "long",
      max_positions: 5,
      qty_type: "percent",
      quantity: 0.2,
      indicators: [],
    },
  ],
  initial_capital: 100000,
};

// Two distinct strategies so per-strategy breakdown (Strategies tab) has >1
// strategy in the resulting trades/equity curves.
export const MULTI_STRATEGY = {
  name: "Multi Strategy",
  strategies: [
    {
      name: "Fast",
      entry_setup: "C > ma_10",
      exit_rule: "C < ma_10",
      side: "long",
      max_positions: 3,
      qty_type: "percent",
      quantity: 0.15,
      indicators: [],
    },
    {
      name: "Slow",
      entry_setup: "C > ma_50",
      exit_rule: "C < ma_50",
      side: "long",
      max_positions: 3,
      qty_type: "percent",
      quantity: 0.15,
      indicators: [],
    },
  ],
  initial_capital: 100000,
};

// Custom test fixture
type Fixtures = {
  api: ApiHelper;
  desk: DeskPage;
};

export const test = base.extend<Fixtures>({
  api: async ({ request }, use) => {
    const api = new ApiHelper(request);
    await use(api);
  },
  desk: async ({ page }, use) => {
    const desk = new DeskPage(page);
    await use(desk);
  },
});

export { expect };
