import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

import ProbeResults from "../ProbeResults";
import type { ProbeResult } from "@/types/run";

const RESULT: ProbeResult = {
  data_source: "demo_etf",
  max_dates: 1500,
  strategies: [
    {
      name: "S1",
      entry_setup: "C > MA(5)",
      total_bars: 1000,
      entry_matches: 420,
      match_rate: 0.42,
      symbols_with_matches: 3,
      total_symbols: 5,
      sampled: true,
      error: null,
    },
  ],
  error: null,
};

const ZERO_MATCH: ProbeResult = {
  data_source: "demo_etf",
  max_dates: 1500,
  strategies: [
    {
      name: "Strict",
      entry_setup: "RSI(2) < 0",
      total_bars: 1000,
      entry_matches: 0,
      match_rate: 0,
      symbols_with_matches: 0,
      total_symbols: 5,
      sampled: true,
      error: null,
    },
  ],
  error: null,
};

describe("ProbeResults (X25)", () => {
  it("renders per-strategy match rate and counts", () => {
    render(<ProbeResults result={RESULT} onClose={vi.fn()} />);
    expect(screen.getByText("S1")).toBeTruthy();
    expect(screen.getByText(/C > MA\(5\)/)).toBeTruthy();
    // 42% match rate rendered somewhere.
    expect(screen.getByText(/42(\.0)?%/)).toBeTruthy();
    expect(screen.getByText(/420/)).toBeTruthy();
  });

  it("warns when a strategy matched 0 bars", () => {
    render(<ProbeResults result={ZERO_MATCH} onClose={vi.fn()} />);
    expect(screen.getByText(/0 (entry )?match/i)).toBeTruthy();
  });

  it("surfaces a top-level error", () => {
    render(
      <ProbeResults
        result={{ data_source: "demo_etf", max_dates: 1500, strategies: [], error: "No data loaded" }}
        onClose={vi.fn()}
      />,
    );
    expect(screen.getByText(/No data loaded/)).toBeTruthy();
  });

  it("calls onClose when dismissed", () => {
    const fn = vi.fn();
    render(<ProbeResults result={RESULT} onClose={fn} />);
    fireEvent.click(screen.getByRole("button", { name: /dismiss|close/i }));
    expect(fn).toHaveBeenCalled();
  });
});
