import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import PtsSourceEditor from "../PtsSourceEditor";

const SOURCE = [
  "Portfolio: Demo",
  "    Capital: 100000",
  "",
  "Strategy: Momentum",
  "    EntrySetup: C > ma_20",
].join("\n");

describe("PtsSourceEditor interactive diagnostics", () => {
  it("renders a diagnostic with a resolvable path as a click-to-jump button", () => {
    render(
      <PtsSourceEditor
        value={SOURCE}
        onChange={vi.fn()}
        diagnostics={[
          { level: "error", path: "strategies[0].entry_setup", message: "bad entry" },
        ]}
      />,
    );
    const btn = screen.getByRole("button", { name: /bad entry/i });
    expect(btn).toBeTruthy();
    // Clicking should not throw (jumps to line 5 in the editor).
    fireEvent.click(btn);
  });

  it("shows a line-number hint for a resolvable diagnostic", () => {
    render(
      <PtsSourceEditor
        value={SOURCE}
        onChange={vi.fn()}
        diagnostics={[
          { level: "error", path: "strategies[0].entry_setup", message: "bad entry" },
        ]}
      />,
    );
    // entry_setup of the first strategy is on source line 5.
    expect(screen.getByText(/L5/)).toBeTruthy();
  });

  it("renders unresolvable diagnostics as plain (non-button) rows", () => {
    render(
      <PtsSourceEditor
        value={SOURCE}
        onChange={vi.fn()}
        diagnostics={[{ level: "error", path: "", message: "global problem" }]}
      />,
    );
    expect(screen.queryByRole("button", { name: /global problem/i })).toBeNull();
    expect(screen.getByText("global problem")).toBeTruthy();
  });
});
