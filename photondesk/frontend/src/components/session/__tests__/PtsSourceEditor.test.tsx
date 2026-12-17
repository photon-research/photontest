import { describe, it, expect, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import PtsSourceEditor from "../PtsSourceEditor";

describe("PtsSourceEditor", () => {
  it("renders the editor container", () => {
    render(<PtsSourceEditor value="" onChange={vi.fn()} diagnostics={[]} />);
    expect(screen.getByTestId("pts-source-editor")).toBeTruthy();
  });

  it("shows error diagnostics in the panel", () => {
    render(
      <PtsSourceEditor
        value="bad"
        onChange={vi.fn()}
        diagnostics={[{ level: "error", message: "Strategy section must have a name" }]}
      />,
    );
    expect(screen.getByText("Strategy section must have a name")).toBeTruthy();
  });

  it("shows warning diagnostics in the panel", () => {
    render(
      <PtsSourceEditor
        value="ok"
        onChange={vi.fn()}
        diagnostics={[{ level: "warning", message: "Lossy export" }]}
      />,
    );
    expect(screen.getByText("Lossy export")).toBeTruthy();
  });

  it("does not show diagnostics panel when empty", () => {
    const { container } = render(
      <PtsSourceEditor value="ok" onChange={vi.fn()} diagnostics={[]} />,
    );
    expect(container.querySelector(".border-t.border-slate-700")).toBeNull();
  });
});
