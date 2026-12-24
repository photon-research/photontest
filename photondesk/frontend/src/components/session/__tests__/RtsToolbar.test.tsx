import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

vi.mock("../EngineOptionsPopover", () => ({
  default: (props: { engineOptions: Record<string, unknown>; onChange: (key: string, value: unknown) => void }) => (
    <button data-testid="engine-selector" onClick={() => props.onChange("core", "rust")}>{String(props.engineOptions.core ?? "python")}</button>
  ),
}));

import RtsToolbar from "../RtsToolbar";

const props = { saving: false, running: false, onRun: vi.fn(), onReport: vi.fn(), hasScan: false, hasSignal: false };

describe("RtsToolbar", () => {
  it("keeps history, run on save and engine options behind More", () => {
    const onEngineOptionChange = vi.fn();
    const onHistory = vi.fn();
    const onRunOnSaveChange = vi.fn();
    render(<RtsToolbar {...props} engineOptions={{ core: "python" }} onEngineOptionChange={onEngineOptionChange} onHistory={onHistory} onRunOnSaveChange={onRunOnSaveChange} />);
    expect(screen.queryByTestId("rts-history")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "More" }));
    fireEvent.click(screen.getByTestId("engine-selector"));
    expect(onEngineOptionChange).toHaveBeenCalledWith("core", "rust");
    fireEvent.click(screen.getByLabelText("Run on save"));
    expect(onRunOnSaveChange).toHaveBeenCalledWith(true);
    fireEvent.click(screen.getByTestId("rts-history"));
    expect(onHistory).toHaveBeenCalled();
    expect(screen.queryByTestId("rts-history")).toBeNull();
  });

  it("offers Scan only with a Scan section, Signal only with a condition, and reports only after a Test", () => {
    const { rerender } = render(<RtsToolbar {...props} onReport={null} />);
    expect(screen.queryByTestId("rts-run-scan")).toBeNull();
    expect(screen.getByTestId("rts-robustness").getAttribute("title")).toBe("Run a Test first");
    expect(screen.queryByTestId("rts-signal")).toBeNull();
    rerender(<RtsToolbar {...props} hasScan hasSignal />);
    expect(screen.getByTestId("rts-run-scan")).toBeTruthy();
    fireEvent.click(screen.getByTestId("rts-robustness"));
    expect(props.onReport).toHaveBeenLastCalledWith("robustness");
    fireEvent.click(screen.getByTestId("rts-signal"));
    expect(props.onReport).toHaveBeenLastCalledWith("signal");
  });

  it("offers Paper trade this beside Orders once nothing is missing", () => {
    const onPaper = vi.fn();
    const toolbar = (waits: string | null) => <RtsToolbar {...props} onPaper={onPaper} paperWaits={waits} />;
    const { rerender } = render(toolbar("Test the script first"));
    const button = screen.getByRole("button", { name: "Paper trade this" });
    expect(button).toHaveProperty("disabled", true);
    expect(button.title).toBe("Test the script first");
    expect(button.previousElementSibling).toBe(screen.getByTestId("rts-run-orders"));
    rerender(toolbar(null));
    fireEvent.click(button);
    expect(onPaper).toHaveBeenCalledOnce();
  });
});
