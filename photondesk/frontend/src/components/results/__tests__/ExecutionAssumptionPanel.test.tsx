import { render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

const { getExecutionPreview } = vi.hoisted(() => ({
  getExecutionPreview: vi.fn(),
}));

vi.mock("@/api/runs", () => ({ getExecutionPreview }));

import ExecutionAssumptionPanel from "../ExecutionAssumptionPanel";
import type { RunResult } from "@/types/run";

const RUN: RunResult = {
  id: "run-1",
  session_id: "session-1",
  run_number: 1,
  status: "completed",
  error_message: null,
  metrics: {},
  equity_series: null,
  trades: [],
  duration_ms: 100,
  created_at: "2026-01-01T00:00:00Z",
  logs: [],
  receipt: {
    engine: {
      options: {
        entry_time: "next_open",
        use_prev_bar_for_entries: true,
        entry_order_days: 1,
        slippage_bps: 2,
        commission_rate: 1,
        fee_model: "per_share",
        ambiguity_mode: "ohlc_conservative",
        fill_price_round_step: 0.01,
        qty_round_step: 1,
      },
    },
    timing_trace: {
      sample_count: 4,
      phase_value_counts: { signal: 2, fill: 2 },
    },
    temporal_contract: {
      timeframe: "1h",
      source_clock: {
        source_timeframe: "1m",
        test_timeframe: "1h",
        timezone: "America/New_York",
        calendar: "XNYS",
        session: "rth",
      },
      test_clock: { bar_size: "1h" },
      strategy_clocks: {
        Daily: { bar_size: "1d" },
        Hourly: { bar_size: "1h" },
      },
      execution_sources: {
        symbols: {
          SPY: { timeframe: "1m", timing: "observed_interval" },
          COARSE: { timeframe: "1d", open_close_timing: "known_session_boundary" },
        },
      },
    },
    financial_model: {
      fees: {
        commission_rate: 1,
        commission: -1.25,
        commission_fixed: 2,
        per_strategy: [{ name: "Momentum", commission: -0.5, commission_rate: 0.5 }],
      },
      carrying_and_roll: { cash_interest_rate_annual: 0.02 },
    },
  },
};

const PREVIEW = {
  schema_version: "photontest.run-preview.v1",
  stage: "data_bound",
  manifest_id: "manifest-1",
  manifest_sha256: "digest-1",
  fields: { engine: "photon_v3" },
  semantic_field_provenance: {
    timeframe: "loader_fact",
    session: "explicit_configuration",
    adjustment: "unavailable",
  },
  data_trust: {
    pit_status: "verified",
    statement: "fixture trust statement",
  },
  data_identity: { provider: "fixture" },
};

describe("ExecutionAssumptionPanel", () => {
  it("renders stored execution assumptions and the three provenance states", async () => {
    getExecutionPreview.mockResolvedValue(PREVIEW);

    render(<ExecutionAssumptionPanel run={RUN} />);

    await waitFor(() => expect(getExecutionPreview).toHaveBeenCalledWith("session-1", "run-1"));
    expect(await screen.findByText("Execution assumptions")).toBeTruthy();
    expect(screen.getByText(/entry_time=next_open/)).toBeTruthy();
    expect(screen.getAllByText(/slippage_bps=2/).length).toBeGreaterThan(0);
    expect(screen.getByText(/commission_rate=1 bps/)).toBeTruthy();
    expect(screen.getByText(/commission=-1.25 \(account currency per fill\)/)).toBeTruthy();
    expect(screen.getByText(/Momentum: commission=-0.5 \(account currency per fill\)/)).toBeTruthy();
    expect(screen.queryByText(/commission=-1.25 bps/)).toBeNull();
    expect(screen.getByText(/cash_interest_rate_annual=0.02 \(annual fraction\)/)).toBeTruthy();
    expect(screen.getByText(/Momentum: commission=-0.5 \(account currency per fill\), commission_rate=0.5 bps/)).toBeTruthy();
    expect(screen.getByText(/Stored with the completed run/)).toBeTruthy();
    expect(screen.getByText("Loader fact")).toBeTruthy();
    expect(screen.getByText("Explicit configuration")).toBeTruthy();
    expect(screen.getByText("Unavailable")).toBeTruthy();
    expect(screen.getByText("verified")).toBeTruthy();
    expect(screen.getByText("digest-1")).toBeTruthy();
    expect(screen.getByTestId("temporal-contract-summary")).toBeTruthy();
    expect(screen.getByText(/1m.*→.*1h/)).toBeTruthy();
    expect(screen.getByText(/Daily: 1d; Hourly: 1h/)).toBeTruthy();
    expect(screen.getByText(/rth.*XNYS.*America\/New_York/)).toBeTruthy();
    expect(screen.getByText(/COARSE: 1d \(known session boundary\)/)).toBeTruthy();
  });

  it("says the run stored no preview when the answer is null (RTS runs)", async () => {
    getExecutionPreview.mockResolvedValue(null);

    render(<ExecutionAssumptionPanel run={RUN} />);

    expect(await screen.findByText("This run stored no execution preview.")).toBeTruthy();
    expect(screen.queryByText(/Loading stored preview/)).toBeNull();
    expect(screen.queryByText(/not available/)).toBeNull();
  });
});
