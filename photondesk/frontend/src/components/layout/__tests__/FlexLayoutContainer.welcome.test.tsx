// frontend/src/components/layout/__tests__/FlexLayoutContainer.welcome.test.tsx
//
// X2: addWelcomeTab() — reopenable Getting Started. Unlike the other add*
// handlers (which are exercised against the no-op FakeModel elsewhere), this
// suite uses the REAL flexlayout-react Model/Actions/DockLocation (which run
// headlessly without DOM) and only stubs the <Layout> renderer, so we can
// assert that a Welcome tab is actually inserted / re-focused.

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

function countWelcomeTabs(json: string): number {
  return (json.match(/"component":"welcome"/g) ?? []).length;
}

describe("FlexLayoutContainer addWelcomeTab (X2)", () => {
  beforeEach(() => {
    localStorage.clear();
  });

  it("re-opens a closable Getting Started tab after the default one was replaced", () => {
    const ref = createRef<FlexLayoutHandle>();
    render(
      <FlexLayoutContainer
        ref={ref}
        workspaceKey="workspace-0"
        initialModelJson={{
          global: {},
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                selected: 0,
                children: [
                  {
                    type: "tab",
                    name: "Momentum",
                    component: "session",
                    config: { type: "session", sessionId: "session-1" },
                  },
                ],
              },
            ],
          },
        }}
      />,
    );

    // No Welcome tab to start (the default Welcome was normalized away because a
    // real session tab exists).
    expect(countWelcomeTabs(screen.getByTestId("layout-model").textContent ?? "")).toBe(0);

    act(() => {
      ref.current?.addWelcomeTab();
    });

    const json = screen.getByTestId("layout-model").textContent ?? "";
    expect(countWelcomeTabs(json)).toBe(1);
    // Re-opened Welcome must be user-closable (the default one is not).
    const reopened = JSON.parse(json) as Record<string, unknown>;
    const tab = findWelcomeTab(reopened.layout);
    expect(tab?.enableClose).not.toBe(false);
  });

  it("focuses the existing Welcome tab instead of adding a duplicate", () => {
    const ref = createRef<FlexLayoutHandle>();
    render(
      <FlexLayoutContainer ref={ref} workspaceKey="workspace-0" />,
    );

    // Default model already has exactly one Welcome tab.
    expect(countWelcomeTabs(screen.getByTestId("layout-model").textContent ?? "")).toBe(1);

    act(() => {
      ref.current?.addWelcomeTab();
    });

    // Still exactly one — re-opening focuses rather than duplicating.
    expect(countWelcomeTabs(screen.getByTestId("layout-model").textContent ?? "")).toBe(1);
  });
});

function findWelcomeTab(node: unknown): Record<string, unknown> | null {
  if (!node || typeof node !== "object") return null;
  const record = node as Record<string, unknown>;
  if (record.type === "tab" && record.component === "welcome") {
    return record;
  }
  const children = Array.isArray(record.children) ? record.children : [];
  for (const child of children) {
    const found = findWelcomeTab(child);
    if (found) return found;
  }
  return null;
}
