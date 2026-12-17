// frontend/src/components/session/__tests__/StrategyCard.test.tsx

import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import StrategyCard from "../StrategyCard";
import { defaultStrategy } from "@/types/portfolio";

// Mock ExpressionField since CodeMirror doesn't work in happy-dom
vi.mock("../ExpressionField", () => ({
  default: ({ label, value, optional }: any) => (
    <div data-testid={`expr-${label}`}>
      <span>{label}</span>
      {optional && <span>optional</span>}
      <span>{value}</span>
    </div>
  ),
}));

describe("StrategyCard", () => {
  const defaults = {
    strategy: defaultStrategy(),
    index: 0,
    onChange: vi.fn(),
    onRemove: vi.fn(),
  };

  it("renders strategy name input", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByDisplayValue("Strategy_1")).toBeTruthy();
  });

  it("renders side dropdown", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByDisplayValue("long")).toBeTruthy();
  });

  it("renders group input", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByPlaceholderText("group")).toBeTruthy();
  });

  it("calls onChange when group changes", () => {
    const fn = vi.fn();
    render(<StrategyCard {...defaults} onChange={fn} />);
    fireEvent.change(screen.getByPlaceholderText("group"), {
      target: { value: "momentum" },
    });
    expect(fn).toHaveBeenCalledWith(0, expect.objectContaining({ group: "momentum" }));
  });

  it("sends null group for empty string", () => {
    const fn = vi.fn();
    const strat = { ...defaults.strategy, group: "old" };
    render(<StrategyCard {...defaults} strategy={strat} onChange={fn} />);
    fireEvent.change(screen.getByPlaceholderText("group"), {
      target: { value: "" },
    });
    expect(fn).toHaveBeenCalledWith(0, expect.objectContaining({ group: null }));
  });

  it("renders expression fields for entry and exit", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByText("Entry Setup")).toBeTruthy();
    expect(screen.getByText("Exit Rule")).toBeTruthy();
  });

  it("renders max positions input", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByDisplayValue("5")).toBeTruthy();
  });

  it("explains decimal percent quantity units", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByText(/0\.2 = 20% of equity/)).toBeTruthy();
  });

  it("calls onChange when name changes", () => {
    const fn = vi.fn();
    render(<StrategyCard {...defaults} onChange={fn} />);
    fireEvent.change(screen.getByDisplayValue("Strategy_1"), {
      target: { value: "MyStrat" },
    });
    expect(fn).toHaveBeenCalledWith(0, expect.objectContaining({ name: "MyStrat" }));
  });

  it("renders remove button", () => {
    render(<StrategyCard {...defaults} />);
    expect(screen.getByTitle("Remove strategy")).toBeTruthy();
  });

  it("has collapsible advanced orders section", () => {
    render(<StrategyCard {...defaults} />);
    const toggle = screen.getByText(/advanced/i);
    expect(toggle).toBeTruthy();
  });
});

it("edits the decision clock while retaining authored fields", () => {
  const onChange = vi.fn();
  const strategy = { ...defaultStrategy(), bar_size: "weekly", daily_setup: "V > 0", custom_setting: 17, is_tracker: true };
  render(<StrategyCard strategy={strategy} index={2} onChange={onChange} onRemove={vi.fn()} />);
  fireEvent.change(screen.getByLabelText("Strategy timeframe"), { target: { value: "1h" } });
  expect(onChange).toHaveBeenCalledWith(2, expect.objectContaining({
    decision_timeframe: "1h", bar_size: undefined, daily_setup: "V > 0", custom_setting: 17, is_tracker: true,
  }));
});

it("shows a saved Daily Setup in the existing advanced panel", () => {
  render(<StrategyCard strategy={{ ...defaultStrategy(), daily_setup: "V > 0" }} index={0} onChange={vi.fn()} onRemove={vi.fn()} />);
  fireEvent.click(screen.getByText("Advanced Orders"));
  expect(screen.getByTestId("expr-Daily Setup").textContent).toContain("V > 0");
});

it("authors Day TIF fields in the existing advanced panel", () => {
  const onChange = vi.fn();
  render(<StrategyCard strategy={defaultStrategy()} index={0} onChange={onChange} onRemove={vi.fn()} />);
  fireEvent.click(screen.getByText("Advanced Orders"));
  fireEvent.change(screen.getByLabelText("Entry order TIF"), { target: { value: "day" } });
  fireEvent.change(screen.getByLabelText("Exit limit TIF"), { target: { value: "day" } });
  fireEvent.change(screen.getByLabelText("Exit stop TIF"), { target: { value: "day" } });
  expect(onChange).toHaveBeenNthCalledWith(1, 0, expect.objectContaining({ entry_order_tif: "day" }));
  expect(onChange).toHaveBeenNthCalledWith(2, 0, expect.objectContaining({ exit_limit_tif: "day" }));
  expect(onChange).toHaveBeenNthCalledWith(3, 0, expect.objectContaining({ exit_stop_tif: "day" }));
});

it("selects an authored session without dropping the decision clock", () => {
  const onChange = vi.fn();
  render(<StrategyCard strategy={{ ...defaultStrategy(), decision_timeframe: "1h" }} index={0}
    sessionNames={["early", "rth"]} onChange={onChange} onRemove={vi.fn()} />);
  fireEvent.change(screen.getByLabelText("Strategy session"), { target: { value: "early" } });
  expect(onChange).toHaveBeenCalledWith(0, expect.objectContaining({ session: "early", decision_timeframe: "1h" }));
});


it.each([true, false, undefined])("shows tracker role only when declared: %s", (is_tracker) => {
  render(<StrategyCard strategy={{ ...defaultStrategy(), is_tracker }} index={0} onChange={vi.fn()} onRemove={vi.fn()} />);
  expect(screen.queryByText("Tracker") !== null).toBe(is_tracker === true);
});
