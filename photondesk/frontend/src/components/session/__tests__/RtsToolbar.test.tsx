import { describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";

vi.mock("../EngineOptionsPopover", () => ({
  default: (props: { engineOptions: Record<string, unknown>; onChange: (key: string, value: unknown) => void }) => (
    <button data-testid="engine-selector" onClick={() => props.onChange("core", "rust")}>{String(props.engineOptions.core ?? "python")}</button>
  ),
}));

import RtsToolbar from "../RtsToolbar";

describe("RtsToolbar", () => {
  it("exposes the existing engine options control and forwards selection changes", () => {
    const onEngineOptionChange = vi.fn();
    render(<RtsToolbar saving={false} running={false} onRun={vi.fn()} engineOptions={{ core: "python" }} onEngineOptionChange={onEngineOptionChange} />);
    fireEvent.click(screen.getByTestId("engine-selector"));
    expect(onEngineOptionChange).toHaveBeenCalledWith("core", "rust");
  });
});
