import { render, screen, fireEvent } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import LibraryTree from "../LibraryTree";
import type { LibraryEntry } from "@/types/library";

const MOCK_TREE: LibraryEntry = {
  name: "",
  path: "",
  type: "dir",
  children: [
    {
      name: "advanced",
      path: "advanced",
      type: "dir",
      children: [
        { name: "bollinger.py", path: "advanced/bollinger.py", type: "file", file_format: "py", title: "Bollinger MR", strategy_count: 1 },
      ],
    },
    { name: "simple.py", path: "simple.py", type: "file", file_format: "py", title: "Simple Strategy", description: "A basic test", strategy_count: 1 },
    { name: "portfolio.py", path: "portfolio.py", type: "file", file_format: "py", title: "Portfolio", strategy_count: 3 },
  ],
};

describe("LibraryTree", () => {
  it("renders root files and directories", () => {
    render(<LibraryTree tree={MOCK_TREE} onSelect={vi.fn()} onOpen={vi.fn()} selectedPath={null} />);
    expect(screen.getByText("advanced")).toBeTruthy();
    expect(screen.getByText("Simple Strategy")).toBeTruthy();
    expect(screen.getByText("Portfolio")).toBeTruthy();
  });

  it("shows strategy count badge for portfolios", () => {
    render(<LibraryTree tree={MOCK_TREE} onSelect={vi.fn()} onOpen={vi.fn()} selectedPath={null} />);
    expect(screen.getByText("3")).toBeTruthy();
  });

  it("expands directory on click", () => {
    render(<LibraryTree tree={MOCK_TREE} onSelect={vi.fn()} onOpen={vi.fn()} selectedPath={null} />);
    fireEvent.click(screen.getByText("advanced"));
    expect(screen.getByText("Bollinger MR")).toBeTruthy();
  });

  it("calls onSelect on single click", () => {
    const onSelect = vi.fn();
    render(<LibraryTree tree={MOCK_TREE} onSelect={onSelect} onOpen={vi.fn()} selectedPath={null} />);
    fireEvent.click(screen.getByText("Simple Strategy"));
    expect(onSelect).toHaveBeenCalledWith(expect.objectContaining({ path: "simple.py" }));
  });

  it("calls onOpen on double click", () => {
    const onOpen = vi.fn();
    render(<LibraryTree tree={MOCK_TREE} onSelect={vi.fn()} onOpen={onOpen} selectedPath={null} />);
    fireEvent.doubleClick(screen.getByText("Simple Strategy"));
    expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ path: "simple.py" }));
  });

  it("highlights selected file", () => {
    render(<LibraryTree tree={MOCK_TREE} onSelect={vi.fn()} onOpen={vi.fn()} selectedPath="simple.py" />);
    const item = screen.getByText("Simple Strategy").closest("[data-library-path]");
    expect(item?.className).toContain("bg-indigo");
  });

  it("items are real buttons: Enter on a file opens it (G4)", () => {
    const onSelect = vi.fn();
    const onOpen = vi.fn();
    render(<LibraryTree tree={MOCK_TREE} onSelect={onSelect} onOpen={onOpen} selectedPath={null} />);
    const file = screen.getByRole("button", { name: /Simple Strategy/ });
    fireEvent.keyDown(file, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith(expect.objectContaining({ path: "simple.py" }));
    expect(onOpen).toHaveBeenCalledWith(expect.objectContaining({ path: "simple.py" }));
    const dir = screen.getByRole("button", { name: /advanced/ });
    expect(dir.getAttribute("aria-expanded")).toBe("false");
  });
});
