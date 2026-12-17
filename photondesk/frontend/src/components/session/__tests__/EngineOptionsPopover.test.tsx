import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import type { EngineOptionField } from "@/types/engineOptions";

const loadEngineOptionsSchema = vi.fn<() => Promise<EngineOptionField[]>>();
vi.mock("@/api/engineOptions", () => ({
  loadEngineOptionsSchema: () => loadEngineOptionsSchema(),
}));

import EngineOptionsPopover from "../EngineOptionsPopover";

const SCHEMA: EngineOptionField[] = [
  { key: "engine", control: "select", default: "photon", options: ["photon", "advanced_fast"], description: "Backtest engine to use", section: "common" },
  { key: "shared_cash", control: "toggle", default: true, options: null, description: "Share capital across strategies", section: "common" },
  { key: "timeframe", control: "text", default: "1d", options: null, description: "Canonical bar timeframe", section: "common" },
  { key: "symbols_include", control: "json", default: null, options: null, description: "Symbols to include", section: "common" },
  { key: "selector_mode", control: "select", default: null, options: ["sequential", "turns"], description: "Explicit candidate selection mode", section: "advanced" },
  { key: "trading_days_per_year", control: "number", default: 252, options: null, description: "Annualization sessions per year", section: "advanced" },
  { key: "track_excursions", control: "toggle", default: false, options: null, description: "Track per-trade MAE/MFE", section: "advanced" },
  { key: "dtype", control: "select", default: null, options: ["float32", "float64"], description: "NumPy dtype for Python-strategy indicator calculations", section: "advanced" },
];

function openPopover() {
  fireEvent.click(screen.getByRole("button", { name: /engine options/i }));
}

describe("EngineOptionsPopover", () => {
  beforeEach(() => {
    loadEngineOptionsSchema.mockReset();
    loadEngineOptionsSchema.mockResolvedValue(SCHEMA);
  });

  it("renders gear button and keeps the popover hidden by default", () => {
    render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: /engine options/i })).toBeTruthy();
    expect(screen.queryByText("Common")).toBeNull();
  });

  it("shows a loading line, then the common section with advanced collapsed", async () => {
    render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    openPopover();
    expect(screen.getByText("Loading options…")).toBeTruthy();
    expect(await screen.findByText("Common")).toBeTruthy();
    expect(screen.getByText("engine")).toBeTruthy();
    expect(screen.getByText("Backtest engine to use")).toBeTruthy();
    expect(screen.getByRole("button", { name: /advanced/i }).getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("trading_days_per_year")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /advanced/i }));
    expect(screen.getByText("trading_days_per_year")).toBeTruthy();
    expect((screen.getByLabelText("trading_days_per_year") as HTMLInputElement).value).toBe("252");
  });

  it("shows dtype only for portfolios with a Python strategy (a no-op otherwise)", async () => {
    const view = render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    openPopover();
    fireEvent.click(await screen.findByRole("button", { name: /advanced/i }));
    expect(screen.getByText("track_excursions")).toBeTruthy();
    expect(screen.queryByText("dtype")).toBeNull();
    view.rerender(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} hasPythonStrategy />);
    expect(screen.getByText("dtype")).toBeTruthy();
  });

  it("shows an unavailable line when the schema fails to load", async () => {
    loadEngineOptionsSchema.mockRejectedValue(new Error("down"));
    render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    openPopover();
    expect(await screen.findByText("Engine options unavailable")).toBeTruthy();
    expect(screen.queryByText("Common")).toBeNull();
  });

  it("calls onChange when a select value changes", async () => {
    const onChange = vi.fn();
    render(<EngineOptionsPopover engineOptions={{}} onChange={onChange} />);
    openPopover();
    const engineSelect = await screen.findByDisplayValue("photon");
    fireEvent.change(engineSelect, { target: { value: "advanced_fast" } });
    expect(onChange).toHaveBeenCalledWith("engine", "advanced_fast");
  });

  it("offers a default choice for selects without a schema default and clears with an empty value", async () => {
    const onChange = vi.fn();
    render(<EngineOptionsPopover engineOptions={{ selector_mode: "turns" }} onChange={onChange} />);
    openPopover();
    fireEvent.click(await screen.findByRole("button", { name: /advanced/i }));
    const select = screen.getByLabelText("selector_mode") as HTMLSelectElement;
    expect(select.value).toBe("turns");
    expect(Array.from(select.options).map((o) => o.textContent)).toEqual(["default", "sequential", "turns"]);
    fireEvent.change(select, { target: { value: "" } });
    expect(onChange).toHaveBeenCalledWith("selector_mode", "");
  });

  it("calls onChange when a toggle is clicked", async () => {
    const onChange = vi.fn();
    render(<EngineOptionsPopover engineOptions={{ shared_cash: true }} onChange={onChange} />);
    openPopover();
    fireEvent.click(await screen.findByLabelText("Share capital across strategies"));
    expect(onChange).toHaveBeenCalledWith("shared_cash", false);
  });

  it("parses JSON values and passes raw text through otherwise", async () => {
    const onChange = vi.fn();
    render(<EngineOptionsPopover engineOptions={{}} onChange={onChange} />);
    openPopover();
    const box = await screen.findByLabelText("symbols_include");
    fireEvent.change(box, { target: { value: '["SPY","QQQ"]' } });
    expect(onChange).toHaveBeenLastCalledWith("symbols_include", ["SPY", "QQQ"]);
    fireEvent.change(box, { target: { value: "SPY" } });
    expect(onChange).toHaveBeenLastCalledWith("symbols_include", "SPY");
  });

  it("keeps a saved legacy engine value as an extra entry", async () => {
    render(<EngineOptionsPopover engineOptions={{ engine: "portfolio_deprecated" }} onChange={vi.fn()} />);
    openPopover();
    expect(await screen.findByText("portfolio_deprecated (legacy saved value)")).toBeTruthy();
    expect((screen.getByLabelText("engine") as HTMLSelectElement).value).toBe("portfolio_deprecated");
  });

  it("search filters by key and description and reveals advanced matches", async () => {
    render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    openPopover();
    const search = await screen.findByLabelText("Search engine options");
    fireEvent.change(search, { target: { value: "MAE" } });
    expect(screen.getByText("track_excursions")).toBeTruthy();
    expect(screen.queryByText("engine")).toBeNull();
    expect(screen.queryByText("Common")).toBeNull();
    fireEvent.change(search, { target: { value: "shared_c" } });
    expect(screen.getByText("shared_cash")).toBeTruthy();
    expect(screen.queryByText("track_excursions")).toBeNull();
    fireEvent.change(search, { target: { value: "zzz" } });
    expect(screen.getByText("No matching options")).toBeTruthy();
  });

  it("closes on Escape", async () => {
    render(<EngineOptionsPopover engineOptions={{}} onChange={vi.fn()} />);
    openPopover();
    expect(await screen.findByText("Common")).toBeTruthy();
    fireEvent.keyDown(document, { key: "Escape" });
    expect(screen.queryByText("Common")).toBeNull();
  });
});
