// Opening a sweep's results twice selects its tab instead of stacking a copy
// (the palette, the run list and the sweep panel all open the same tab).
import { createRef } from "react";
import { act, render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import FlexLayoutContainer, { type FlexLayoutHandle } from "../FlexLayoutContainer";

vi.mock("flexlayout-react", async () => {
  const actual = await vi.importActual<typeof import("flexlayout-react")>("flexlayout-react");
  return {
    ...actual,
    Layout: ({ model }: { model: { toJson: () => unknown } }) => (
      <div data-testid="layout-model">{JSON.stringify(model.toJson())}</div>
    ),
  };
});

vi.mock("../TabContent", () => ({
  default: () => <div>Tab Content</div>,
}));

function sweepTabs(): string[] {
  const json = screen.getByTestId("layout-model").textContent ?? "";
  return json.match(/"sweepId":"[^"]+"/g) ?? [];
}

describe("FlexLayoutContainer addSweepResultsTab", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("selects the open tab of a sweep instead of adding a duplicate", () => {
    const ref = createRef<FlexLayoutHandle>();
    render(<FlexLayoutContainer ref={ref} workspaceKey="workspace-0" />);

    act(() => ref.current?.addSweepResultsTab("session-1", "sweep-a"));
    act(() => ref.current?.addSweepResultsTab("session-1", "sweep-b"));
    act(() => ref.current?.addSweepResultsTab("session-1", "sweep-a"));

    expect(sweepTabs()).toEqual(['"sweepId":"sweep-a"', '"sweepId":"sweep-b"']);
  });
});
