import { createRef } from "react";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import FlexLayoutContainer, {
  type FlexLayoutHandle,
  isValidLayoutModelJson,
  listSessionIdsInLayoutJson,
  isSessionTabConfig,
  pruneInvalidSessionTabsFromLayoutJson,
  selectTabInActiveTabset,
} from "../FlexLayoutContainer";

const { FakeModel, latestLayoutState } = vi.hoisted(() => {
  class HoistedFakeModel {
    private json: Record<string, unknown>;

    constructor(json: Record<string, unknown>) {
      this.json = json;
    }

    static fromJson(json: Record<string, unknown>) {
      return new HoistedFakeModel(json);
    }

    toJson() {
      return this.json;
    }

    visitNodes() {}

    doAction() {}
  }

  return {
    FakeModel: HoistedFakeModel,
    latestLayoutState: {
      current: null as {
        model: InstanceType<typeof HoistedFakeModel>;
        onModelChange?: (model: InstanceType<typeof HoistedFakeModel>) => void;
      } | null,
    },
  };
});

vi.mock("flexlayout-react", () => {
  return {
    Layout: ({
      model,
      onModelChange,
      onContextMenu,
    }: {
      model: InstanceType<typeof FakeModel>;
      onModelChange?: (model: InstanceType<typeof FakeModel>) => void;
      onContextMenu?: (node: unknown, event: { preventDefault: () => void; clientX: number; clientY: number }) => void;
    }) => {
      latestLayoutState.current = { model, onModelChange };
      return (
        <div>
          <div data-testid="layout-model">{JSON.stringify(model.toJson())}</div>
          <button
            data-testid="layout-context-target"
            onContextMenu={(event) => {
              onContextMenu?.({
                getType: () => "tab",
                getId: () => "session-1-tab",
                isEnableClose: () => true,
                getParent: () => ({
                  getChildren: () => [
                    {
                      getType: () => "tab",
                      getId: () => "welcome-tab",
                      isEnableClose: () => false,
                    },
                    {
                      getType: () => "tab",
                      getId: () => "session-1-tab",
                      isEnableClose: () => true,
                    },
                    {
                      getType: () => "tab",
                      getId: () => "compare-tab",
                      isEnableClose: () => true,
                    },
                    {
                      getType: () => "tab",
                      getId: () => "data-explorer-tab",
                      isEnableClose: () => true,
                    },
                  ],
                }),
              } as never, {
                preventDefault: () => event.preventDefault(),
                clientX: 40,
                clientY: 60,
              });
            }}
          >
            tab
          </button>
        </div>
      );
    },
    Model: FakeModel,
    Actions: {},
    DockLocation: { CENTER: "center" },
  };
});

vi.mock("../TabContent", () => ({
  default: () => <div>Tab Content</div>,
}));

describe("FlexLayoutContainer", () => {
  beforeEach(() => {
    localStorage.clear();
    latestLayoutState.current = null;
  });

  afterEach(() => {
    vi.unstubAllEnvs();
  });

  it("accepts a layout with a tabset and tab", () => {
    expect(isValidLayoutModelJson({
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            children: [{ type: "tab", component: "welcome" }],
          },
        ],
      },
    })).toBe(true);
  });

  it("rejects a layout without a usable tab tree", () => {
    expect(isValidLayoutModelJson({
      layout: {
        type: "row",
        children: [],
      },
    })).toBe(false);
    expect(isValidLayoutModelJson({
      layout: {
        type: "tabset",
        children: [{ type: "tab" }],
      },
    })).toBe(false);
  });

  it("removes invalid persisted layout json and falls back to the default model", () => {
    localStorage.setItem("flexlayout:workspace-0", JSON.stringify({
      layout: {
        type: "row",
        children: [],
      },
    }));

    render(<FlexLayoutContainer workspaceKey="workspace-0" />);

    expect(localStorage.getItem("flexlayout:workspace-0")).toBeNull();
    expect(screen.getByTestId("layout-model").textContent).toContain("Welcome");
  });

  it("resetToDefault clears persisted state and remounts the default model", () => {
    localStorage.setItem("flexlayout:workspace-0", JSON.stringify({
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            children: [{ type: "tab", name: "Custom", component: "custom" }],
          },
        ],
      },
    }));

    const ref = createRef<FlexLayoutHandle>();
    render(<FlexLayoutContainer ref={ref} workspaceKey="workspace-0" />);

    expect(screen.getByTestId("layout-model").textContent).toContain("Custom");

    act(() => {
      ref.current?.resetToDefault();
    });

    expect(localStorage.getItem("flexlayout:workspace-0")).toBeNull();
    expect(screen.getByTestId("layout-model").textContent).toContain("Welcome");
  });

  it("shows tab close options in the tab context menu", () => {
    render(<FlexLayoutContainer workspaceKey="workspace-0" />);

    fireEvent.contextMenu(screen.getByTestId("layout-context-target"));

    expect(screen.getByText("Close")).toBeTruthy();
    expect(screen.getByText("Close Others (2)")).toBeTruthy();
    expect(screen.getByText("Close to the Right (2)")).toBeTruthy();
    expect(screen.getByText("Close All (3)")).toBeTruthy();
  });

  it("reports the selected session from a restored layout", async () => {
    const onSessionFocusChange = vi.fn();

    render(
      <FlexLayoutContainer
        workspaceKey="workspace-0"
        onSessionFocusChange={onSessionFocusChange}
        initialModelJson={{
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                selected: 1,
                children: [
                  { type: "tab", name: "Welcome", component: "welcome", config: { type: "welcome" } },
                  { type: "tab", name: "Momentum Demo", component: "session", config: { type: "session", sessionId: "session-1" } },
                ],
              },
            ],
          },
        }}
      />,
    );

    await waitFor(() => {
      expect(onSessionFocusChange).toHaveBeenLastCalledWith("session-1");
    });
  });

  it("says whether the Live page is in front, also after another tab is picked", async () => {
    const onLiveFocusChange = vi.fn();
    const layout = (selected: number, active = 0) => ({ layout: { type: "row", children: [
      { type: "tabset", selected, active: active === 0, children: [
        { type: "tab", name: "Dip", component: "session", config: { type: "session", sessionId: "s" } },
        { type: "tab", name: "Live Trading", component: "live-dashboard", config: { type: "live-dashboard" } }] },
      { type: "tabset", selected: 0, active: active === 1, children: [
        { type: "tab", name: "Gap", component: "session", config: { type: "session", sessionId: "g" } }] },
    ] } });
    render(<FlexLayoutContainer workspaceKey="workspace-0" onLiveFocusChange={onLiveFocusChange} initialModelJson={layout(1)} />);
    await waitFor(() => expect(onLiveFocusChange).toHaveBeenLastCalledWith(true));
    act(() => { latestLayoutState.current?.onModelChange?.(FakeModel.fromJson(layout(0))); });
    expect(onLiveFocusChange).toHaveBeenLastCalledWith(false);
    act(() => { latestLayoutState.current?.onModelChange?.(FakeModel.fromJson(layout(1, 1))); }); // Live beside it, not in front
    expect(onLiveFocusChange).toHaveBeenLastCalledWith(false);
  });

  it("reports session focus changes when the layout model changes", () => {
    const onSessionFocusChange = vi.fn();

    render(
      <FlexLayoutContainer
        workspaceKey="workspace-0"
        onSessionFocusChange={onSessionFocusChange}
      />,
    );

    act(() => {
      latestLayoutState.current?.onModelChange?.(
        FakeModel.fromJson({
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                selected: 0,
                children: [
                  {
                    type: "tab",
                    name: "Session A",
                    component: "session",
                    config: { type: "session", sessionId: "session-2" },
                  },
                ],
              },
            ],
          },
        }),
      );
    });

    expect(onSessionFocusChange).toHaveBeenLastCalledWith("session-2");
  });

  it("prefers the active tabset when resolving focused session state", async () => {
    const onSessionFocusChange = vi.fn();

    render(
      <FlexLayoutContainer
        workspaceKey="workspace-0"
        onSessionFocusChange={onSessionFocusChange}
        initialModelJson={{
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                active: true,
                selected: 0,
                children: [
                  { type: "tab", name: "Compare", component: "compare", config: { type: "compare" } },
                ],
              },
              {
                type: "tabset",
                selected: 0,
                children: [
                  {
                    type: "tab",
                    name: "Session B",
                    component: "session",
                    config: { type: "session", sessionId: "session-3" },
                  },
                ],
              },
            ],
          },
        }}
      />,
    );

    await waitFor(() => {
      expect(onSessionFocusChange).toHaveBeenLastCalledWith(null);
    });
  });

  it("prunes session tabs whose ids are no longer valid", () => {
    const pruned = pruneInvalidSessionTabsFromLayoutJson(
      {
        layout: {
          type: "row",
          children: [
            {
              type: "tabset",
              selected: 1,
              children: [
                {
                  type: "tab",
                  name: "Compare",
                  component: "compare",
                  config: { type: "compare" },
                },
                {
                  type: "tab",
                  name: "Deleted Session",
                  component: "session",
                  config: { type: "session", sessionId: "stale-session" },
                },
                {
                  type: "tab",
                  name: "Recovered Session",
                  component: "session",
                  config: { type: "session", sessionId: "s-valid" },
                },
              ],
            },
          ],
        },
      },
      ["s-valid"],
    );

    expect(listSessionIdsInLayoutJson(pruned)).toEqual(["s-valid"]);
    expect(JSON.stringify(pruned)).not.toContain("stale-session");
  });

  it("matches only the SESSION tab of a session, not its Compare tab (B2)", () => {
    expect(isSessionTabConfig({ type: "session", sessionId: "s1" }, "s1")).toBe(true);
    expect(isSessionTabConfig({ type: "compare", sessionId: "s1" }, "s1")).toBe(false);
    expect(isSessionTabConfig({ type: "session", sessionId: "s2" }, "s1")).toBe(false);
    expect(isSessionTabConfig(undefined, "s1")).toBe(false);
  });

  it("prunes deleted compare tabs and only prunes live tabs while live is off (B15)", () => {
    const layout = {
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            selected: 0,
            children: [
              { type: "tab", name: "Compare: gone", component: "compare", config: { type: "compare", sessionId: "gone" } },
              { type: "tab", name: "Compare: ok", component: "compare", config: { type: "compare", sessionId: "s-valid" } },
              { type: "tab", name: "Compare", component: "compare", config: { type: "compare" } },
              { type: "tab", name: "Live Trading", component: "live-dashboard", config: { type: "live-dashboard" } },
            ],
          },
        ],
      },
    } as Parameters<typeof pruneInvalidSessionTabsFromLayoutJson>[0];

    vi.stubEnv("VITE_PHOTONDESK_LIVE", "off");
    const pruned = pruneInvalidSessionTabsFromLayoutJson(layout, ["s-valid"]);
    const text = JSON.stringify(pruned);
    expect(text).not.toContain("Compare: gone");
    expect(text).toContain("Compare: ok");
    expect(text).toContain('"name":"Compare"');
    expect(text).not.toContain("live-dashboard");

    vi.stubEnv("VITE_PHOTONDESK_LIVE", "on");
    const retained = pruneInvalidSessionTabsFromLayoutJson(layout, ["s-valid"]);
    expect(JSON.stringify(retained)).toContain("live-dashboard");
  });

  it("does not rewrite a layout that has no stale tabs (no update loop)", () => {
    const onModelJsonChange = vi.fn();
    render(
      <FlexLayoutContainer
        workspaceKey="workspace-loop"
        validSessionIds={["s1"]}
        onModelJsonChange={onModelJsonChange}
        initialModelJson={{
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                children: [
                  { type: "tab", name: "S1", component: "session", config: { type: "session", sessionId: "s1" } },
                  { type: "tab", name: "Compare: S1", component: "compare", config: { type: "compare", sessionId: "s1" } },
                ],
              },
            ],
          },
        }}
      />,
    );
    expect(onModelJsonChange).not.toHaveBeenCalled();
  });

  it("drops legacy agent tabs while preserving supported tabs", () => {
    const pruned = pruneInvalidSessionTabsFromLayoutJson(
      {
        layout: {
          type: "row",
          children: [
            {
              type: "tabset",
              selected: 0,
              children: [
                {
                  type: "tab",
                  name: "Agent",
                  component: "agent",
                  config: { type: "agent" },
                },
                {
                  type: "tab",
                  name: "Compare",
                  component: "compare",
                  config: { type: "compare" },
                },
              ],
            },
          ],
        },
      },
      [],
    );

    expect(JSON.stringify(pruned)).not.toContain('"agent"');
    expect(JSON.stringify(pruned)).toContain('"compare"');
  });

  it("replaces an agent-only server layout with the normal Welcome layout", () => {
    render(
      <FlexLayoutContainer
        workspaceKey="workspace-0"
        validSessionIds={[]}
        initialModelJson={{
          layout: {
            type: "row",
            children: [
              {
                type: "tabset",
                children: [
                  {
                    type: "tab",
                    name: "Agent",
                    component: "agent",
                    config: { type: "agent" },
                  },
                ],
              },
            ],
          },
        }}
      />,
    );

    expect(screen.getByTestId("layout-model").textContent).toContain("Welcome");
    expect(screen.getByTestId("layout-model").textContent).not.toContain('"agent"');
  });

  it("replaces an agent-only local layout with the normal Welcome layout", () => {
    localStorage.setItem("flexlayout:workspace-0", JSON.stringify({
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            children: [
              {
                type: "tab",
                name: "Agent",
                component: "agent",
                config: { type: "agent" },
              },
            ],
          },
        ],
      },
    }));

    render(<FlexLayoutContainer workspaceKey="workspace-0" validSessionIds={[]} />);

    expect(screen.getByTestId("layout-model").textContent).toContain("Welcome");
    expect(screen.getByTestId("layout-model").textContent).not.toContain('"agent"');
  });

  describe("selectTabInActiveTabset (jump-to-tab-N)", () => {
    function makeFakeModel(tabIds: string[], selected = 0) {
      const tabs = tabIds.map((id) => ({
        getType: () => "tab",
        getId: () => id,
      }));
      const activeTabset = {
        getChildren: () => tabs,
        getSelected: () => selected,
      };
      const doAction = vi.fn();
      const model = {
        getActiveTabset: () => activeTabset,
        getMaximizedTabset: () => null,
        doAction,
      };
      return { model: model as never, doAction };
    }

    it("selects the tab at a valid 0-based index in the active tabset", () => {
      const { model, doAction } = makeFakeModel(["a", "b", "c"]);
      const action = { type: "selectTab", id: "b" };
      const result = selectTabInActiveTabset(model, 1, () => action as never);
      expect(result).toBe(true);
      expect(doAction).toHaveBeenCalledWith(action);
    });

    it("returns false (no-op) for an out-of-range index", () => {
      const { model, doAction } = makeFakeModel(["a", "b"]);
      const result = selectTabInActiveTabset(model, 5, () => ({}) as never);
      expect(result).toBe(false);
      expect(doAction).not.toHaveBeenCalled();
    });

    it("returns false when there is no active tabset", () => {
      const doAction = vi.fn();
      const model = {
        getActiveTabset: () => null,
        getMaximizedTabset: () => null,
        doAction,
      };
      const result = selectTabInActiveTabset(model as never, 0, () => ({}) as never);
      expect(result).toBe(false);
      expect(doAction).not.toHaveBeenCalled();
    });
  });

  it("inserts the fallback active session tab when the current layout has none", async () => {
    render(
      <FlexLayoutContainer
        workspaceKey="workspace-0"
        fallbackSessionTab={{ id: "session-boot", name: "Momentum Demo" }}
      />,
    );

    await waitFor(() => {
      const layoutJson = screen.getByTestId("layout-model").textContent ?? "";
      expect(layoutJson).toContain("session-boot");
      expect(layoutJson).toContain("Momentum Demo");
    });
  });
});
