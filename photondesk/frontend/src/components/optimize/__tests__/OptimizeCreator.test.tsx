import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const createOptimization = vi.fn().mockResolvedValue({ id: "o1", status: "pending" });
const createWalkForwardOptimization = vi.fn().mockResolvedValue({ id: "w1", status: "pending" });

const { useOptimizeStore } = vi.hoisted(() => {
  // Built lazily so it reads the (hoisted-after) `createOptimization` mock, and
  // honors the Zustand selector form: useOptimizeStore((s) => s.createOptimization).
  const getState = () => ({ createOptimization, createWalkForwardOptimization });
  const hook = (selector?: (s: ReturnType<typeof getState>) => unknown) =>
    selector ? selector(getState()) : getState();
  return { useOptimizeStore: Object.assign(vi.fn(hook), { getState: vi.fn(getState) }) };
});

vi.mock("@/stores/optimizeStore", () => ({ useOptimizeStore }));

import OptimizeCreator from "../OptimizeCreator";

const SAMPLE_CONFIG = {
  initial_capital: 100000,
  strategies: [{ name: "RSI2", max_positions: 5, entry_setup: "RSI(2) < 15", exit_rule: "RSI(2) > 50" }],
  engine_options: { commission: 0.001 },
};

describe("OptimizeCreator", () => {
  beforeEach(() => {
    createOptimization.mockClear();
    createWalkForwardOptimization.mockClear();
    createOptimization.mockResolvedValue({ id: "o1", status: "pending" });
  });

  it("opens the builder and scrolls it into view when initially expanded", () => {
    const scrollIntoView = vi.fn();
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: scrollIntoView });
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} initiallyExpanded />);
    expect(screen.getByLabelText(/parameter path/i)).toBeTruthy();
    expect(scrollIntoView).toHaveBeenCalled();
  });

  it("renders a collapsed launcher", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    expect(screen.getByText(/optimize/i)).toBeTruthy();
  });

  it("shows seed zero as the default placeholder", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    expect((screen.getByLabelText("Seed") as HTMLInputElement).placeholder).toBe("0");
  });

  it("expands to show the param-space builder + objective/method controls", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    expect(screen.getByText(/add parameter/i)).toBeTruthy();
    expect(screen.getByLabelText(/objective/i)).toBeTruthy();
    expect(screen.getByLabelText(/method/i)).toBeTruthy();
  });

  it("disables start until at least one valid parameter is defined", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    expect(screen.getByText(/start optimization/i).closest("button")).toHaveProperty("disabled", true);
  });

  it("creates the optimization and dispatches photondesk:open-optimize so the tab opens", async () => {
    const dispatchSpy = vi.spyOn(window, "dispatchEvent");
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));

    fireEvent.change(screen.getByLabelText(/parameter path/i), {
      target: { value: "engine.max_positions" },
    });
    fireEvent.change(screen.getByLabelText(/parameter values/i), { target: { value: "5, 10, 15" } });

    fireEvent.click(screen.getByText(/start optimization/i));
    await waitFor(() => expect(createOptimization).toHaveBeenCalledTimes(1));

    const [sessionArg, spec] = createOptimization.mock.calls[0] as [
      string,
      { params: { path: string; values?: unknown[] }[]; objective?: string; method?: string },
    ];
    expect(sessionArg).toBe("s1");
    expect(spec.params[0].path).toBe("engine.max_positions");
    expect(spec.params[0].values).toEqual([5, 10, 15]);

    const event = dispatchSpy.mock.calls
      .map((c) => c[0])
      .find(
        (e) => e instanceof CustomEvent && e.type === "photondesk:open-optimize",
      ) as CustomEvent | undefined;
    expect(event).toBeTruthy();
    expect(event?.detail).toEqual({ sessionId: "s1", optimizationId: "o1" });
    dispatchSpy.mockRestore();
  });

  it("only offers objectives that resolve to real metric keys (no dead _oos/_is variants)", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    const select = screen.getByLabelText(/objective/i) as HTMLSelectElement;
    const values = Array.from(select.options).map((o) => o.value);
    // Dead objectives that resolved to a None metric key are gone (R1.7).
    expect(values).not.toContain("cagr_oos");
    expect(values).not.toContain("max_dd_oos");
    expect(values).not.toContain("sharpe_is");
    // Real, resolving objectives are present.
    expect(values).toContain("sharpe");
    expect(values).toContain("car_mdd");
    expect(values).toContain("max_drawdown");
  });

  it("emits direction='max' for a maximize objective (default sharpe)", async () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    fireEvent.change(screen.getByLabelText(/parameter path/i), { target: { value: "engine.max_positions" } });
    fireEvent.change(screen.getByLabelText(/parameter values/i), { target: { value: "5, 10, 15" } });
    fireEvent.click(screen.getByText(/start optimization/i));
    await waitFor(() => expect(createOptimization).toHaveBeenCalledTimes(1));
    const [, spec] = createOptimization.mock.calls[0] as [string, { direction?: string }];
    expect(spec.direction).toBe("max");
  });

  it("emits direction='min' when a minimize-style objective (max_drawdown) is selected (R1.7)", async () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    fireEvent.change(screen.getByLabelText(/parameter path/i), { target: { value: "engine.max_positions" } });
    fireEvent.change(screen.getByLabelText(/parameter values/i), { target: { value: "5, 10, 15" } });
    fireEvent.change(screen.getByLabelText(/objective/i), { target: { value: "max_drawdown" } });
    fireEvent.click(screen.getByText(/start optimization/i));
    await waitFor(() => expect(createOptimization).toHaveBeenCalledTimes(1));
    const [, spec] = createOptimization.mock.calls[0] as [string, { objective?: string; direction?: string }];
    expect(spec.objective).toBe("max_drawdown");
    expect(spec.direction).toBe("min");
  });

  it("opens automatically when the photondesk:new-optimization event targets this session", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    // Collapsed initially — the add-parameter affordance is not shown.
    expect(screen.queryByText(/add parameter/i)).toBeNull();
    fireEvent(
      window,
      new CustomEvent("photondesk:new-optimization", { detail: { sessionId: "s1" } }),
    );
    expect(screen.getByText(/add parameter/i)).toBeTruthy();
  });

  it("launches genuine walk-forward evaluation through its dedicated endpoint", async () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} />);
    fireEvent.click(screen.getByRole("button", { name: /research \/ optimize/i }));
    fireEvent.change(screen.getByLabelText(/evaluation mode/i), { target: { value: "walk_forward" } });
    fireEvent.change(screen.getByLabelText(/parameter path/i), { target: { value: "engine.max_positions" } });
    fireEvent.change(screen.getByLabelText(/parameter values/i), { target: { value: "5, 10" } });
    fireEvent.change(screen.getByLabelText(/walk-forward windows/i), { target: { value: "4" } });
    fireEvent.click(screen.getByRole("button", { name: /start walk-forward/i }));

    await waitFor(() => expect(createWalkForwardOptimization).toHaveBeenCalledTimes(1));
    expect(createOptimization).not.toHaveBeenCalled();
    const [sessionArg, spec] = createWalkForwardOptimization.mock.calls[0];
    expect(sessionArg).toBe("s1");
    expect(spec).toMatchObject({
      objective: "sharpe",
      n_windows: 4,
      anchored: true,
      warmup_bars: 60,
      capture_candidate_oos: true,
    });
  });

  it("an open request expands it in the requested walk-forward mode", () => {
    render(<OptimizeCreator sessionId="s1" config={SAMPLE_CONFIG} openSignal={1} requestedRunMode="walk_forward" />);
    expect((screen.getByLabelText("Evaluation mode") as HTMLSelectElement).value).toBe("walk_forward");
  });
});
