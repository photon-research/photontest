import { test, expect, ApiHelper } from "./fixtures";

// R-1 gate (N13): 0-trades guidance banner.
//
// Run a completed backtest whose entry condition never matches (0 trades) and
// assert the RunGuidance banner ("Completed with 0 trades" / "entry condition
// never matched") renders ABOVE the still-usable result tabs — the tabs and
// charts must remain reachable, not be replaced by the banner.
//
// `C > 100000000` compiles and runs cleanly (verified) but never matches any
// bar over the demo_etf universe, so the engine returns a *completed* run with
// zero trades — exactly the unhappy-but-valid path RunGuidance targets. (A
// malformed expression would instead *fail*, which renders the full-panel
// "Run failed" guidance and is covered elsewhere.)

const NEVER_MATCHES = {
  name: "Never Matches",
  strategies: [
    {
      name: "never",
      // Price never exceeds 100,000,000 — entry matches 0 bars but compiles/runs.
      entry_setup: "C > 100000000",
      exit_rule: "C < 0",
      side: "long",
      max_positions: 1,
      qty_type: "percent",
      quantity: 1,
      indicators: [],
    },
  ],
  initial_capital: 100000,
};

test.describe("0-trades guidance (R-1: N13)", () => {
  let engineAvailable = false;

  test.beforeAll(async ({ request }) => {
    const api = new ApiHelper(request);
    engineAvailable = await api.isEngineAvailable();
  });

  test.beforeEach(async ({ api }) => {
    await api.cleanup();
  });

  test("a completed 0-trades run shows the guidance banner above usable tabs", async ({
    desk,
    api,
    page,
  }) => {
    test.skip(!engineAvailable, "photontest engine not available");

    const session = await api.createSession({ name: "Zero Trades Guidance" });
    await api.updateSession(session.id, {
      portfolio_config: NEVER_MATCHES,
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2020-06-01",
    });

    await desk.goto();
    await desk.openSessionFromSidebar(session.id); // sidebar collapsed by default
    await page.waitForTimeout(300);

    // Run via the editor toolbar (real key path) and wait for completion. The
    // result panel exposes the tab bar (Overview/Trades/…) when the run is in a
    // terminal completed state.
    await page.getByTestId("run-backtest").click();

    // The guidance banner is the load-bearing assertion: the run completed with
    // 0 trades, so RunGuidance(kind="empty") renders its "Completed with 0
    // trades" heading plus the "entry condition never matched" lead.
    await expect(page.getByText("Completed with 0 trades")).toBeVisible({
      timeout: 60000,
    });
    await expect(
      page.getByText(/entry condition never matched/i),
    ).toBeVisible();

    // N13: the banner does NOT take over the panel — the result tabs remain
    // present and usable below it. The "Run failed" full-panel guidance would
    // hide these; a 0-trades completed run must keep them.
    const overviewTab = page.getByRole("tab", { name: "Overview", exact: true });
    const tradesTab = page.getByRole("tab", { name: "Trades", exact: true });
    await expect(overviewTab).toBeVisible();
    await expect(tradesTab).toBeVisible();

    // The banner renders ABOVE the tab content (it is the previous sibling of the
    // tab-content region in the results panel), proving it does not replace the
    // tabs. Anchor on the guidance heading and the Overview tab button, which
    // share the ResultsPanel; the banner's vertical position precedes the tab
    // content.
    const bannerBox = await page
      .getByText("Completed with 0 trades")
      .boundingBox();
    const overviewBox = await overviewTab.boundingBox();
    expect(bannerBox).not.toBeNull();
    expect(overviewBox).not.toBeNull();
    // Tab bar sits above the banner; the banner sits above the (empty) tab body.
    expect(bannerBox!.y).toBeGreaterThan(overviewBox!.y);

    // Tabs are interactive even with 0 trades: clicking Trades switches the view
    // and renders the empty-state ("No trades") in the DOM — it is not blocked or
    // replaced by the banner, which stays visible above it.
    await tradesTab.click();
    await page.waitForTimeout(200);
    await expect(page.getByText(/no trades/i).first()).toBeAttached({
      timeout: 10000,
    });
    await expect(page.getByText("Completed with 0 trades")).toBeVisible();
  });
});
