import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const createSweep = vi.fn().mockResolvedValue({ id: "sw1", status: "pending", total_runs: 6 });

const { useSweepStore } = vi.hoisted(() => ({
  useSweepStore: Object.assign(
    vi.fn(() => ({
      activeSweeps: {},
      createSweep,
      cancelSweep: vi.fn(),
    })),
    {
      getState: vi.fn(() => ({
        activeSweeps: {},
        createSweep,
        cancelSweep: vi.fn(),
      })),
    },
  ),
}));

vi.mock("@/stores/sweepStore", () => ({ useSweepStore }));

const { useSweepProgress } = vi.hoisted(() => ({
  useSweepProgress: vi.fn(() => null),
}));

vi.mock("@/hooks/useSweepProgress", () => ({ useSweepProgress }));

import SweepCreator from "../SweepCreator";

const SAMPLE_CONFIG = {
  initial_capital: 100000,
  strategies: [
    { name: "RSI2", max_positions: 5, quantity: 0.2, entry_setup: "RSI(2) < 15", exit_rule: "RSI(2) > 50" },
  ],
  engine_options: { commission: 0.001 },
};

describe("SweepCreator", () => {
  it("opens the builder and scrolls it into view when initially expanded", () => {
    const scrollIntoView = vi.fn();
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: scrollIntoView });
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} initiallyExpanded />);
    expect(screen.getByRole("button", { name: /add parameter/i })).toBeTruthy();
    expect(scrollIntoView).toHaveBeenCalled();
  });

  it("renders collapsed state with expand button", () => {
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    expect(screen.getByText(/parameter sweep/i)).toBeTruthy();
  });

  it("expands to show parameter inputs when clicked", () => {
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));
    expect(screen.getByText(/add parameter/i)).toBeTruthy();
  });

  it("disables start button when no parameters are defined", () => {
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));
    const startBtn = screen.queryByText(/start sweep/i);
    if (startBtn) {
      expect(startBtn.closest("button")).toHaveProperty("disabled", true);
    }
  });

  it("renders with null config gracefully", () => {
    render(<SweepCreator sessionId="s1" config={null} />);
    expect(screen.getByText(/parameter sweep/i)).toBeTruthy();
  });

  it("exposes an objective metric selector (defaulting to Sharpe)", () => {
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));
    const objective = screen.getByLabelText(/objective metric/i) as HTMLSelectElement;
    expect(objective).toBeTruthy();
    expect(objective.value).toBe("Sharpe");
  });

  it("submits the chosen objective metric and a polarity-derived direction", async () => {
    createSweep.mockClear();
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));

    // Pick a parameter + two values so the sweep is startable (>= 2 runs).
    const paramSelect = screen.getByDisplayValue(/select parameter/i);
    fireEvent.change(paramSelect, { target: { value: "strategies.0.max_positions" } });
    const valuesInput = screen.getByPlaceholderText("3, 5, 10");
    fireEvent.change(valuesInput, { target: { value: "3, 5, 10" } });

    // Choose MaxDD as the objective — a "lower is better" metric, so the sweep
    // should minimize it (sort_ascending = true).
    const objective = screen.getByLabelText(/objective metric/i);
    fireEvent.change(objective, { target: { value: "MaxDD" } });

    fireEvent.click(screen.getByText(/start sweep/i));
    await waitFor(() => expect(createSweep).toHaveBeenCalledTimes(1));
    const [, spec] = createSweep.mock.calls[0] as [string, { sort_by: string; sort_ascending: boolean }];
    expect(spec.sort_by).toBe("MaxDD");
    expect(spec.sort_ascending).toBe(true);
  });

  it("dispatches photondesk:sweep-completed and calls onSweepComplete when a sweep finishes (X11)", async () => {
    const running = {
      activeSweeps: { s1: { id: "sw1", status: "running", total_runs: 6 } },
      createSweep,
      cancelSweep: vi.fn(),
    };
    useSweepStore.mockReturnValue(running as never);

    const onSweepComplete = vi.fn();
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    try {
      const { rerender } = render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} onSweepComplete={onSweepComplete} />);
      expect(onSweepComplete).not.toHaveBeenCalled();
      // The store moves the watched sweep to a finished status.
      useSweepStore.mockReturnValue({
        ...running,
        activeSweeps: { s1: { id: "sw1", status: "completed", total_runs: 6 } },
      } as never);
      rerender(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} onSweepComplete={onSweepComplete} />);

      await waitFor(() => expect(onSweepComplete).toHaveBeenCalledWith("sw1"));
      const event = dispatchSpy.mock.calls
        .map((c) => c[0])
        .find((e) => e instanceof CustomEvent && e.type === "photondesk:sweep-completed") as CustomEvent | undefined;
      expect(event).toBeTruthy();
      expect(event?.detail).toEqual({ sessionId: "s1", sweepId: "sw1" });
    } finally {
      // Restore defaults for any later tests.
      useSweepStore.mockReturnValue({ activeSweeps: {}, createSweep, cancelSweep: vi.fn() } as never);
      dispatchSpy.mockRestore();
    }
  });

  it("shows too-many-combos guidance and blocks grid start when the grid exceeds 200 (L8)", () => {
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));

    // A single param with >200 values blows past the grid limit.
    const paramSelect = screen.getByDisplayValue(/select parameter/i);
    fireEvent.change(paramSelect, { target: { value: "strategies.0.max_positions" } });
    const valuesInput = screen.getByPlaceholderText("3, 5, 10");
    const big = Array.from({ length: 250 }, (_, i) => i + 1).join(", ");
    fireEvent.change(valuesInput, { target: { value: big } });

    // Guidance mentions the limit and suggests random/coarse.
    const guidance = screen.getByTestId("sweep-combo-guidance");
    expect(guidance.textContent?.toLowerCase()).toMatch(/random|coarse/);
    // Start is disabled in grid mode.
    expect(screen.getByText(/start sweep/i).closest("button")).toHaveProperty("disabled", true);
  });

  it("submits search=random with a max_runs cap and a seed when random mode is chosen (L8)", async () => {
    createSweep.mockClear();
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));

    const paramSelect = screen.getByDisplayValue(/select parameter/i);
    fireEvent.change(paramSelect, { target: { value: "strategies.0.max_positions" } });
    const valuesInput = screen.getByPlaceholderText("3, 5, 10");
    const big = Array.from({ length: 250 }, (_, i) => i + 1).join(", ");
    fireEvent.change(valuesInput, { target: { value: big } });

    // Switch to random search; a max-runs control appears and start re-enables.
    fireEvent.change(screen.getByLabelText(/search mode/i), { target: { value: "random" } });
    fireEvent.change(screen.getByLabelText(/max runs/i), { target: { value: "30" } });

    const startBtn = screen.getByText(/start sweep/i).closest("button") as HTMLButtonElement;
    expect(startBtn.disabled).toBe(false);
    fireEvent.click(startBtn);

    await waitFor(() => expect(createSweep).toHaveBeenCalledTimes(1));
    const [, spec] = createSweep.mock.calls[0] as [
      string,
      { search: string; max_runs: number; seed?: number },
    ];
    expect(spec.search).toBe("random");
    expect(spec.max_runs).toBe(30);
    expect(typeof spec.seed).toBe("number");
  });

  it("defaults a 'higher is better' objective to maximize (sort_ascending false)", async () => {
    createSweep.mockClear();
    render(<SweepCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByText(/parameter sweep/i));

    const paramSelect = screen.getByDisplayValue(/select parameter/i);
    fireEvent.change(paramSelect, { target: { value: "strategies.0.max_positions" } });
    const valuesInput = screen.getByPlaceholderText("3, 5, 10");
    fireEvent.change(valuesInput, { target: { value: "3, 5" } });

    fireEvent.click(screen.getByText(/start sweep/i));
    await waitFor(() => expect(createSweep).toHaveBeenCalledTimes(1));
    const [, spec] = createSweep.mock.calls[0] as [string, { sort_by: string; sort_ascending: boolean }];
    expect(spec.sort_by).toBe("Sharpe");
    expect(spec.sort_ascending).toBe(false);
  });
});
