import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import EditorToolbar from "../EditorToolbar";

vi.mock("@/api/data", () => ({
  listDatasets: vi.fn().mockResolvedValue([]),
  listProviders: vi.fn().mockResolvedValue([]),
}));

describe("EditorToolbar", () => {
  const defaults = {
    mode: "guided" as const,
    onModeChange: vi.fn(),
    dataSource: "flexdata:SPY,QQQ",
    startDate: "2020-01-01",
    endDate: "2024-01-01",
    benchmarkSource: "",
    initialCapital: 100000,
    engineOptions: {},
    onFieldChange: vi.fn(),
    onEngineOptionChange: vi.fn(),
    onRun: vi.fn(),
    running: false,
    onToggleReference: vi.fn(),
    referenceVisible: false,
    onToggleSweep: vi.fn(),
    sweepVisible: false,
    onToggleOptimize: vi.fn(),
    optimizeVisible: false,
  };

  it("renders the Optimize toggle and fires its handler", () => {
    const onToggleOptimize = vi.fn();
    render(<EditorToolbar {...defaults} onToggleOptimize={onToggleOptimize} />);
    fireEvent.click(screen.getByRole("button", { name: "Optimize" }));
    expect(onToggleOptimize).toHaveBeenCalledTimes(1);
  });

  it("renders mode toggle buttons", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.getByText("Guided")).toBeTruthy();
    expect(screen.getByText("Source")).toBeTruthy();
  });

  it("shows Source instead of Raw JSON in the toolbar", () => {
    render(<EditorToolbar {...defaults} mode="source" sourceFormat="pts" />);
    expect(screen.getByRole("button", { name: "Source" })).toBeTruthy();
    expect(screen.queryByText("Raw JSON")).toBeNull();
  });

  it("highlights active mode", () => {
    render(<EditorToolbar {...defaults} mode="guided" />);
    const guided = screen.getByText("Guided");
    expect(guided.className).toContain("bg-indigo");
  });

  it("calls onModeChange when mode toggled", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onModeChange={fn} />);
    fireEvent.click(screen.getByText("Source"));
    expect(fn).toHaveBeenCalledWith("source");
  });

  it("shows PTS/JSON selector in source mode", () => {
    render(
      <EditorToolbar
        {...defaults}
        mode="source"
        sourceFormat="pts"
        onSourceFormatChange={vi.fn()}
      />,
    );
    expect(screen.getByText("PTS")).toBeTruthy();
    expect(screen.getByText("JSON")).toBeTruthy();
  });

  it("does not show PTS/JSON selector in guided mode", () => {
    render(<EditorToolbar {...defaults} mode="guided" />);
    expect(screen.queryByText("PTS")).toBeNull();
  });

  it("shows source status badge when provided", () => {
    render(<EditorToolbar {...defaults} mode="source" sourceSyncStatus="synced" />);
    expect(screen.getByText("Source synced")).toBeTruthy();
  });

  it("shows data source badge", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.getByText("flexdata:SPY,QQQ")).toBeTruthy();
  });

  it("renders Run button", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.getByRole("button", { name: /run/i })).toBeTruthy();
  });

  it("disables Run button when running", () => {
    render(<EditorToolbar {...defaults} running={true} />);
    const btn = screen.getByRole("button", { name: /run/i });
    expect(btn).toHaveProperty("disabled", true);
  });

  it("disables Run button when runDisabled", () => {
    render(<EditorToolbar {...defaults} runDisabled={true} />);
    const btn = screen.getByRole("button", { name: /run/i });
    expect(btn).toHaveProperty("disabled", true);
  });

  it("calls onRun when Run clicked", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onRun={fn} />);
    fireEvent.click(screen.getByRole("button", { name: /run/i }));
    expect(fn).toHaveBeenCalled();
  });

  it("renders Probe button and calls onProbe when clicked (X25)", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onProbe={fn} />);
    const btn = screen.getByRole("button", { name: /count signals/i });
    expect(btn).toBeTruthy();
    fireEvent.click(btn);
    expect(fn).toHaveBeenCalled();
  });

  it("does not render Probe button when onProbe is omitted", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.queryByRole("button", { name: /count signals/i })).toBeNull();
  });

  it("disables Probe button while probing (X25)", () => {
    render(<EditorToolbar {...defaults} onProbe={vi.fn()} probing={true} />);
    const btn = screen.getByRole("button", { name: /counting/i });
    expect(btn).toHaveProperty("disabled", true);
  });

  it("renders Export Code button and calls onExportCode when clicked (L13)", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onExportCode={fn} />);
    const btn = screen.getByRole("button", { name: /export code/i });
    expect(btn).toBeTruthy();
    fireEvent.click(btn);
    expect(fn).toHaveBeenCalled();
  });

  it("does not render Export Code button when onExportCode is omitted (L13)", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.queryByRole("button", { name: /export code/i })).toBeNull();
  });

  it("disables Export Code button while exporting (L13)", () => {
    render(<EditorToolbar {...defaults} onExportCode={vi.fn()} exportingCode={true} />);
    const btn = screen.getByRole("button", { name: /exporting/i });
    expect(btn).toHaveProperty("disabled", true);
  });

  it("renders ↩ Revert when onRevertToLastRun is set", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onRevertToLastRun={fn} />);
    const btn = screen.getByRole("button", { name: /Revert/i });
    expect(btn).toBeTruthy();
    fireEvent.click(btn);
    expect(fn).toHaveBeenCalled();
  });

  it("does not render ↩ Revert when onRevertToLastRun is omitted", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.queryByRole("button", { name: /Revert/i })).toBeNull();
  });

  it("renders the focus (maximize results) toggle and calls onToggleFocus (X24)", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onToggleFocus={fn} editorCollapsed={false} />);
    const btn = screen.getByRole("button", { name: /hide editor/i });
    expect(btn).toBeTruthy();
    fireEvent.click(btn);
    expect(fn).toHaveBeenCalled();
  });

  it("does not render the focus toggle when onToggleFocus is omitted (X24)", () => {
    render(<EditorToolbar {...defaults} />);
    expect(screen.queryByRole("button", { name: /hide editor|show editor/i })).toBeNull();
  });

  it("shows a restore affordance when the editor is collapsed (X24)", () => {
    render(<EditorToolbar {...defaults} onToggleFocus={vi.fn()} editorCollapsed={true} />);
    const btn = screen.getByRole("button", { name: /show editor/i });
    expect(btn).toBeTruthy();
    expect(btn.getAttribute("aria-pressed")).toBe("true");
  });

  it("calls onFieldChange when data source entered via manual path input", () => {
    const fn = vi.fn();
    render(<EditorToolbar {...defaults} onFieldChange={fn} />);
    fireEvent.click(screen.getByText("flexdata:SPY,QQQ"));
    const manualInput = screen.getByPlaceholderText(/type a path or symbol/i);
    fireEvent.change(manualInput, { target: { value: "yfinance:AAPL" } });
    fireEvent.keyDown(manualInput, { key: "Enter" });
    expect(fn).toHaveBeenCalledWith("dataSource", "yfinance:AAPL");
  });
});
