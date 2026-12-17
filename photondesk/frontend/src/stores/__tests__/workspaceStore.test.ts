import { describe, it, expect, beforeEach, vi } from "vitest";
import { useWorkspaceStore } from "../workspaceStore";

vi.mock("@/api/workspaces", () => ({
  getWorkspaces: vi.fn(),
  saveWorkspaces: vi.fn(),
}));

import * as api from "@/api/workspaces";

const mockGet = vi.mocked(api.getWorkspaces);
const mockSave = vi.mocked(api.saveWorkspaces);

const DEFAULT_NAMES = ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"];
const DEFAULT_LAYOUTS = [null, null, null, null];

beforeEach(() => {
  useWorkspaceStore.setState({
    names: [...DEFAULT_NAMES],
    layouts: [...DEFAULT_LAYOUTS],
    activeIndex: 0,
    loading: false,
    loaded: false,
  });
  vi.clearAllMocks();
});

describe("useWorkspaceStore", () => {
  it("initializes with 4 default names and index 0", () => {
    const state = useWorkspaceStore.getState();
    expect(state.names).toEqual(DEFAULT_NAMES);
    expect(state.activeIndex).toBe(0);
  });

  it("setActive changes activeIndex", () => {
    useWorkspaceStore.getState().setActive(2);
    expect(useWorkspaceStore.getState().activeIndex).toBe(2);
  });

  it("renameWorkspace updates the correct slot", () => {
    useWorkspaceStore.getState().renameWorkspace(1, "Mean Reversion");
    const { names } = useWorkspaceStore.getState();
    expect(names[1]).toBe("Mean Reversion");
    expect(names[0]).toBe("Workspace 1"); // others unchanged
  });

  it("loadFromServer populates names from API response", async () => {
    mockGet.mockResolvedValue([
      { workspace_id: 0, name: "Alpha", layout_json: { layout: { type: "row", children: [] } }, updated_at: null },
      { workspace_id: 1, name: "Beta", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "Gamma", layout_json: null, updated_at: null },
      { workspace_id: 3, name: "Delta", layout_json: null, updated_at: null },
    ]);
    await useWorkspaceStore.getState().loadFromServer();
    expect(useWorkspaceStore.getState().names).toEqual(["Alpha", "Beta", "Gamma", "Delta"]);
    expect(useWorkspaceStore.getState().layouts[0]).toEqual({ layout: { type: "row", children: [] } });
    expect(useWorkspaceStore.getState().loaded).toBe(true);
  });

  it("saveToServer calls saveWorkspaces with current names and layouts", async () => {
    mockSave.mockResolvedValue([]);
    useWorkspaceStore.setState({
      names: ["X", "Y", "Z", "W"],
      layouts: [{ foo: "bar" }, null, { baz: 1 }, null],
    });
    await useWorkspaceStore.getState().saveToServer();
    expect(mockSave).toHaveBeenCalledWith([
      { workspace_id: 0, name: "X", layout_json: { foo: "bar" } },
      { workspace_id: 1, name: "Y", layout_json: null },
      { workspace_id: 2, name: "Z", layout_json: { baz: 1 } },
      { workspace_id: 3, name: "W", layout_json: null },
    ]);
  });

  it("setWorkspaceLayout updates a single slot", () => {
    useWorkspaceStore.getState().setWorkspaceLayout(2, { tabs: ["x"] });
    expect(useWorkspaceStore.getState().layouts).toEqual([null, null, { tabs: ["x"] }, null]);
  });
});
