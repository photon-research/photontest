import { describe, it, expect } from "vitest";
import { wfoWindowsToTable } from "@/utils/wfo";
import type { WfoWindow } from "@/types/analysis";

const BACKEND_WINDOW: WfoWindow = {
  window_number: 1,
  status: "ok",
  best_config: { "engine.max_positions": 10 },
  is_objective: 1.0,
  is_date_range: ["2020-01-02", "2020-12-31"],
  oos_date_range: ["2021-01-04", "2021-03-31"],
  oos_return: 0.032,
  metrics: {
    Sharpe: { is: 1.42, oos: 1.15 },
    MaxDD: { is: -0.038, oos: -0.045 },
    TotalTrades: { is: 30, oos: 12 },
    ROR: { is: 0.051, oos: 0.032 },
  },
  wfe: 0.81,
};

describe("wfoWindowsToTable", () => {
  it("maps the backend WFO window serialization onto the WFWindow table shape", () => {
    const [w] = wfoWindowsToTable([{ ...BACKEND_WINDOW, metrics: { ...BACKEND_WINDOW.metrics, ROR: { is: 0.051, oos: 0.12 } } }]);
    // Date ranges flatten into start/end fields.
    expect(w.window_number).toBe(1);
    expect(w.is_start).toBe("2020-01-02");
    expect(w.is_end).toBe("2020-12-31");
    expect(w.oos_start).toBe("2021-01-04");
    expect(w.oos_end).toBe("2021-03-31");
    // OOS metrics pulled out of the grouped §5.1 metrics block.
    expect(w.oos_return).toBe(0.032);
    expect(w.oos_sharpe).toBe(1.15);
    expect(w.oos_max_dd).toBe(-0.045);
    expect(w.oos_trades).toBe(12);
    // Paired IS metrics pulled out of the grouped block.
    expect(w.is_sharpe).toBe(1.42);
    expect(w.is_max_dd).toBe(-0.038);
    expect(w.is_return).toBe(0.051);
    expect(w.oos_annualized_return).toBe(0.12);
    expect(w.paired_metrics).toBe(true);
    // Winner + profitability derived from status + OOS return.
    expect(w.best_config).toEqual({ "engine.max_positions": 10 });
    expect(w.profitable).toBe(true);
  });

  it("marks a failed/negative window not profitable and tolerates a missing metrics block", () => {
    const failed: WfoWindow = {
      window_number: 2,
      status: "failed",
      best_config: null,
      is_objective: null,
      is_date_range: ["2021-04-01", "2021-06-30"],
      oos_date_range: ["2021-07-01", "2021-09-30"],
      oos_return: -0.01,
      metrics: {},
      wfe: null,
    };
    const [w] = wfoWindowsToTable([failed]);
    expect(w.profitable).toBe(false);
    expect(w.oos_sharpe).toBe(0);
    expect(w.oos_trades).toBe(0);
    expect(w.is_sharpe).toBeNull();
  });

  it("returns an empty array for empty/absent input", () => {
    expect(wfoWindowsToTable([])).toEqual([]);
    expect(wfoWindowsToTable(undefined)).toEqual([]);
  });
});
