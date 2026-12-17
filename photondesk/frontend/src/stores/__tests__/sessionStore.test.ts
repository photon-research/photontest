// frontend/src/stores/__tests__/sessionStore.test.ts

import { describe, it, expect, beforeEach, vi } from "vitest";
import { useSessionStore } from "../sessionStore";

vi.mock("@/api/sessions", () => ({
  listSessions: vi.fn(),
  createSession: vi.fn(),
  updateSession: vi.fn(),
  deleteSession: vi.fn(),
  cloneSession: vi.fn(),
}));

import * as api from "@/api/sessions";

const mockList = vi.mocked(api.listSessions);
const mockCreate = vi.mocked(api.createSession);
const mockUpdate = vi.mocked(api.updateSession);
const mockDelete = vi.mocked(api.deleteSession);
const mockClone = vi.mocked(api.cloneSession);

beforeEach(() => {
  useSessionStore.setState({
    sessions: [],
    activeSessionId: null,
    loading: false,
    error: null,
  });
  vi.clearAllMocks();
});

describe("useSessionStore", () => {
  it("initializes with empty state", () => {
    const state = useSessionStore.getState();
    expect(state.sessions).toEqual([]);
    expect(state.activeSessionId).toBeNull();
    expect(state.loading).toBe(false);
  });

  it("fetchSessions populates list", async () => {
    mockList.mockResolvedValue([
      {
        id: "s1",
        name: "Session 1",
        workspace_id: 0,
        run_count: 2,
        last_sharpe: 1.2,
        created_at: "2026-01-01",
        updated_at: "2026-01-01",
        notes: "",
        tags: [],
        favorite: false,
      },
    ]);
    await useSessionStore.getState().fetchSessions();
    expect(useSessionStore.getState().sessions).toHaveLength(1);
    expect(useSessionStore.getState().sessions[0].name).toBe("Session 1");
  });

  it("createSession forwards the full create payload", async () => {
    const payload = {
      name: "Momentum Demo",
      workspace_id: 0,
      notes: "Click Run to see the demo.",
      portfolio_config: { strategies: [{ name: "Strategy_1" }] },
      data_source: "demo_etf",
      start_date: "2020-01-01",
      end_date: "2024-01-01",
      engine_options: {},
      tags: ["demo"],
    };
    mockCreate.mockResolvedValue({
      id: "new-id",
      ...payload,
      created_at: "2026-01-01",
      updated_at: "2026-01-01",
      run_count: 0,
      favorite: false,
      source_text: null,
      source_format: null,
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "config",
    });
    const session = await useSessionStore.getState().createSession(payload);
    expect(session.id).toBe("new-id");
    expect(useSessionStore.getState().activeSessionId).toBe("new-id");
    expect(useSessionStore.getState().sessions).toHaveLength(1);
    expect(useSessionStore.getState().sessions[0]).toMatchObject({
      name: "Momentum Demo",
      workspace_id: 0,
      tags: ["demo"],
      favorite: false,
    });
    expect(mockCreate).toHaveBeenCalledWith(payload);
  });

  it("renameSession updates name in list", async () => {
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "Old", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
    });
    mockUpdate.mockResolvedValue({
      id: "s1", name: "New", workspace_id: 0, portfolio_config: null,
      data_source: null, start_date: null, end_date: null, engine_options: null,
      tags: [], favorite: false, notes: "",
      created_at: "", updated_at: "", run_count: 0,
      source_text: null, source_format: null, source_sync_status: "synced", source_diagnostics: [],
      source_origin: "config",
    });
    await useSessionStore.getState().renameSession("s1", "New");
    expect(useSessionStore.getState().sessions[0].name).toBe("New");
  });

  it("deleteSession removes from list and clears active", async () => {
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "A", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
      activeSessionId: "s1",
    });
    mockDelete.mockResolvedValue(undefined);
    await useSessionStore.getState().deleteSession("s1");
    expect(useSessionStore.getState().sessions).toHaveLength(0);
    expect(useSessionStore.getState().activeSessionId).toBeNull();
  });

  it("cloneSession adds clone to list", async () => {
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "Orig", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
    });
    mockClone.mockResolvedValue({
      id: "s2", name: "Orig (copy)", workspace_id: 0, portfolio_config: null,
      data_source: null, start_date: null, end_date: null, engine_options: null,
      tags: [], favorite: false, notes: "",
      created_at: "", updated_at: "", run_count: 0,
      source_text: null, source_format: null, source_sync_status: "synced", source_diagnostics: [],
      source_origin: "config",
    });
    const clone = await useSessionStore.getState().cloneSession("s1");
    expect(clone.id).toBe("s2");
    expect(useSessionStore.getState().sessions).toHaveLength(2);
  });

  it("setActiveSession updates activeSessionId", () => {
    useSessionStore.getState().setActiveSession("s1");
    expect(useSessionStore.getState().activeSessionId).toBe("s1");
  });

  it("toggleFavorite reloads the list of the same workspace, not every workspace", async () => {
    useSessionStore.setState({
      sessions: [{
        id: "s1", name: "A", workspace_id: 2, run_count: 0, last_sharpe: null, tags: [], favorite: false,
        notes: "", created_at: "", updated_at: "",
      }],
    });
    mockUpdate.mockResolvedValue({} as never);
    mockList.mockResolvedValue([]);
    await useSessionStore.getState().toggleFavorite("s1");
    expect(mockUpdate).toHaveBeenCalledWith("s1", { favorite: true });
    expect(mockList).toHaveBeenCalledWith({ workspace_id: 2 });
  });
});
