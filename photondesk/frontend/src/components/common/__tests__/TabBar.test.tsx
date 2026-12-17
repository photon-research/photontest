import { render, screen } from "@testing-library/react";
import { describe, it, expect, vi } from "vitest";
import TabBar from "../TabBar";

const TABS = ["One", "Two", "Three"] as const;

describe("TabBar", () => {
  it("scrolls sideways when the tabs do not fit and keeps the chosen tab in view", () => {
    const scrollIntoView = vi.fn();
    HTMLElement.prototype.scrollIntoView = scrollIntoView;
    const { rerender } = render(<TabBar tabs={TABS} value="One" onChange={() => {}} ariaLabel="Views" />);
    expect(screen.getByRole("tablist").className).toContain("overflow-x-auto");
    scrollIntoView.mockClear();
    rerender(<TabBar tabs={TABS} value="Three" onChange={() => {}} ariaLabel="Views" />);
    expect(scrollIntoView).toHaveBeenCalledTimes(1);
    expect(scrollIntoView.mock.contexts[0]).toBe(screen.getByRole("tab", { name: "Three" }));
  });
});
