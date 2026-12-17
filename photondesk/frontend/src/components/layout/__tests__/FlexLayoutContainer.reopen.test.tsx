// Re-opening an already open portfolio (or cycling tabs) selects it in place.
// Rebuilding the flexlayout Model would remount every tab and reset its view.

import { createRef } from "react";
import { act, render } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { Model, TabNode } from "flexlayout-react";
import FlexLayoutContainer, { type FlexLayoutHandle } from "../FlexLayoutContainer";

const seen: Model[] = [];

vi.mock("flexlayout-react", async () => {
  const actual = await vi.importActual<typeof import("flexlayout-react")>("flexlayout-react");
  return {
    ...actual,
    Layout: ({ model }: { model: Model }) => {
      seen.push(model);
      return <div data-testid="layout" />;
    },
  };
});

vi.mock("../TabContent", () => ({ default: () => <div>Tab Content</div> }));

const sessionTab = (id: string, name: string) => ({
  type: "tab",
  name,
  component: "session",
  config: { type: "session", sessionId: id },
});

function selectedSessionId(model: Model): string | undefined {
  const node = model.getActiveTabset()?.getSelectedNode() as TabNode | undefined;
  return node?.getConfig()?.sessionId;
}

describe("FlexLayoutContainer: selecting an open tab keeps the model", () => {
  beforeEach(() => {
    localStorage.clear();
    seen.length = 0;
  });

  it("addSessionTab on an open portfolio selects it without rebuilding the model", () => {
    const ref = createRef<FlexLayoutHandle>();
    const onModelJsonChange = vi.fn();
    render(
      <FlexLayoutContainer
        ref={ref}
        workspaceKey="workspace-0"
        onModelJsonChange={onModelJsonChange}
        initialModelJson={{
          global: {},
          layout: {
            type: "row",
            children: [{ type: "tabset", active: true, selected: 0, children: [sessionTab("s1", "One"), sessionTab("s2", "Two")] }],
          },
        }}
      />,
    );
    const model = seen[seen.length - 1];
    const before = seen.length;
    expect(selectedSessionId(model)).toBe("s1");

    act(() => ref.current?.addSessionTab("s2", "Two"));
    expect(selectedSessionId(model)).toBe("s2");
    // Same Model instance throughout: no remount of the open tabs.
    expect(seen.slice(before - 1).every((m) => m === model)).toBe(true);
    // The layout is still saved.
    expect(onModelJsonChange).toHaveBeenCalled();

    act(() => ref.current?.selectNextTab());
    expect(selectedSessionId(model)).toBe("s1");
    expect(seen.slice(before - 1).every((m) => m === model)).toBe(true);
  });
});
