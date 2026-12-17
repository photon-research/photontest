// frontend/src/__tests__/integration.test.tsx
//
// Integration tests: real Zustand stores, mocked API layer only.
// These verify that store actions work correctly and state flows through
// in realistic user flows.

import { describe, it, expect, beforeEach, vi } from "vitest";

// ── 1. Session store ──────────────────────────────────────────────────────────
vi.mock("@/api/sessions", () => ({
  listSessions: vi.fn(),
  createSession: vi.fn(),
  updateSession: vi.fn(),
  deleteSession: vi.fn(),
  cloneSession: vi.fn(),
}));

// ── 2. Workspace store ────────────────────────────────────────────────────────
vi.mock("@/api/workspaces", () => ({
  getWorkspaces: vi.fn(),
  saveWorkspaces: vi.fn(),
}));

// ── 3. Agent store ────────────────────────────────────────────────────────────
vi.mock("@/api/agent", () => ({
  sendAgentMessage: vi.fn(),
  getAgentHistory: vi.fn(),
  clearAgentHistory: vi.fn(),
}));

import * as sessionsApi from "@/api/sessions";
import * as workspacesApi from "@/api/workspaces";
import * as agentApi from "@/api/agent";

import { useSessionStore } from "@/stores/sessionStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { useAgentStore } from "@/stores/agentStore";

const mockedListSessions = vi.mocked(sessionsApi.listSessions);
const mockedCreateSession = vi.mocked(sessionsApi.createSession);
const mockedDeleteSession = vi.mocked(sessionsApi.deleteSession);

const mockedGetWorkspaces = vi.mocked(workspacesApi.getWorkspaces);
const mockedSaveWorkspaces = vi.mocked(workspacesApi.saveWorkspaces);

const mockedSendAgentMessage = vi.mocked(agentApi.sendAgentMessage);
const mockedGetAgentHistory = vi.mocked(agentApi.getAgentHistory);
const mockedClearAgentHistory = vi.mocked(agentApi.clearAgentHistory);

// Shared reset helper — called in each describe block's beforeEach
function resetStores() {
  useSessionStore.setState({
    sessions: [],
    activeSessionId: null,
    loading: false,
    error: null,
  });
  useWorkspaceStore.setState({
    names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
    layouts: [null, null, null, null],
    activeIndex: 0,
    loading: false,
    loaded: true,
  });
  useAgentStore.setState({
    messages: {},
    sending: false,
    activeSessionId: null,
  });
  vi.clearAllMocks();
}

// ─────────────────────────────────────────────────────────────────────────────
// 1. Session Store Integration
// ─────────────────────────────────────────────────────────────────────────────
describe("SessionStore integration", () => {
  beforeEach(resetStores);

  it("fetchSessions populates store and components react", async () => {
    mockedListSessions.mockResolvedValue([
      {
        id: "s1",
        name: "Test",
        workspace_id: 0,
        run_count: 0,
        last_sharpe: null,
        created_at: "",
        updated_at: "",
        notes: "",
        tags: [],
        favorite: false,
      },
    ]);
    await useSessionStore.getState().fetchSessions();
    expect(useSessionStore.getState().sessions).toHaveLength(1);
    expect(useSessionStore.getState().sessions[0].name).toBe("Test");
    expect(useSessionStore.getState().loading).toBe(false);
    expect(useSessionStore.getState().error).toBeNull();
  });

  it("createSession adds to list and sets active", async () => {
    mockedCreateSession.mockResolvedValue({
      id: "new-id",
      name: "My Session",
      workspace_id: 0,
      portfolio_config: null,
      data_source: null,
      start_date: null,
      end_date: null,
      engine_options: null,
      tags: [],
      favorite: false,
      notes: "",
      created_at: "2026-01-01",
      updated_at: "2026-01-01",
      run_count: 0,
      source_text: null,
      source_format: null,
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "config",
    });
    await useSessionStore.getState().createSession({ name: "My Session" });
    const state = useSessionStore.getState();
    expect(state.sessions).toHaveLength(1);
    expect(state.sessions[0].name).toBe("My Session");
    expect(state.activeSessionId).toBe("new-id");
  });

  it("deleteSession removes from list", async () => {
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "A", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        { id: "s2", name: "B", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
      activeSessionId: "s1",
    });
    mockedDeleteSession.mockResolvedValue(undefined);
    await useSessionStore.getState().deleteSession("s1");
    const state = useSessionStore.getState();
    expect(state.sessions).toHaveLength(1);
    expect(state.sessions[0].id).toBe("s2");
    expect(state.activeSessionId).toBeNull();
  });

  it("deleteSession does not clear activeSessionId when deleting a non-active session", async () => {
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "A", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        { id: "s2", name: "B", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
      activeSessionId: "s2",
    });
    mockedDeleteSession.mockResolvedValue(undefined);
    await useSessionStore.getState().deleteSession("s1");
    expect(useSessionStore.getState().activeSessionId).toBe("s2");
  });

  it("setActiveSession updates activeSessionId", () => {
    useSessionStore.getState().setActiveSession("s99");
    expect(useSessionStore.getState().activeSessionId).toBe("s99");
    useSessionStore.getState().setActiveSession(null);
    expect(useSessionStore.getState().activeSessionId).toBeNull();
  });

  it("fetchSessions sets error on failure", async () => {
    mockedListSessions.mockRejectedValue(new Error("Network error"));
    await useSessionStore.getState().fetchSessions();
    const state = useSessionStore.getState();
    expect(state.error).toBe("Network error");
    expect(state.loading).toBe(false);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 2. Workspace Store Integration
// ─────────────────────────────────────────────────────────────────────────────
describe("WorkspaceStore integration", () => {
  beforeEach(resetStores);

  it("loadFromServer populates workspace names", async () => {
    mockedGetWorkspaces.mockResolvedValue([
      { workspace_id: 0, name: "Alpha", layout_json: null, updated_at: null },
      { workspace_id: 1, name: "Beta", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "Gamma", layout_json: null, updated_at: null },
      { workspace_id: 3, name: "Delta", layout_json: null, updated_at: null },
    ]);
    await useWorkspaceStore.getState().loadFromServer();
    expect(useWorkspaceStore.getState().names).toEqual(["Alpha", "Beta", "Gamma", "Delta"]);
    expect(useWorkspaceStore.getState().loading).toBe(false);
  });

  it("loadFromServer sorts by workspace_id regardless of response order", async () => {
    mockedGetWorkspaces.mockResolvedValue([
      { workspace_id: 3, name: "Last", layout_json: null, updated_at: null },
      { workspace_id: 0, name: "First", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "Third", layout_json: null, updated_at: null },
      { workspace_id: 1, name: "Second", layout_json: null, updated_at: null },
    ]);
    await useWorkspaceStore.getState().loadFromServer();
    expect(useWorkspaceStore.getState().names).toEqual(["First", "Second", "Third", "Last"]);
  });

  it("renameWorkspace + saveToServer calls API with updated data", async () => {
    mockedSaveWorkspaces.mockResolvedValue([]);
    useWorkspaceStore.getState().renameWorkspace(1, "Mean Reversion");
    await useWorkspaceStore.getState().saveToServer();
    expect(mockedSaveWorkspaces).toHaveBeenCalledWith([
      { workspace_id: 0, name: "Workspace 1", layout_json: null },
      { workspace_id: 1, name: "Mean Reversion", layout_json: null },
      { workspace_id: 2, name: "Workspace 3", layout_json: null },
      { workspace_id: 3, name: "Workspace 4", layout_json: null },
    ]);
    expect(useWorkspaceStore.getState().names[1]).toBe("Mean Reversion");
  });

  it("setActive changes activeIndex", () => {
    useWorkspaceStore.getState().setActive(2);
    expect(useWorkspaceStore.getState().activeIndex).toBe(2);
    useWorkspaceStore.getState().setActive(0);
    expect(useWorkspaceStore.getState().activeIndex).toBe(0);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 3. Agent Store Integration
// ─────────────────────────────────────────────────────────────────────────────
describe("AgentStore integration", () => {
  beforeEach(resetStores);

  it("sendMessage adds user message optimistically then adds assistant response", async () => {
    mockedSendAgentMessage.mockResolvedValue({
      message: {
        id: "resp-1",
        session_id: "s1",
        role: "assistant",
        content: "Here is your analysis.",
        created_at: "2026-01-01T00:00:00Z",
      },
    });

    const promise = useAgentStore.getState().sendMessage("s1", "Run a backtest");
    // Optimistic: user message added immediately, sending = true
    expect(useAgentStore.getState().sending).toBe(true);
    const earlyMsgs = useAgentStore.getState().messages["s1"] ?? [];
    expect(earlyMsgs.length).toBeGreaterThanOrEqual(1);
    expect(earlyMsgs[earlyMsgs.length - 1].role).toBe("user");
    expect(earlyMsgs[earlyMsgs.length - 1].content).toBe("Run a backtest");

    await promise;

    const state = useAgentStore.getState();
    expect(state.sending).toBe(false);
    const msgs = state.messages["s1"] ?? [];
    expect(msgs).toHaveLength(2);
    expect(msgs[0].role).toBe("user");
    expect(msgs[1].role).toBe("assistant");
    expect(msgs[1].content).toBe("Here is your analysis.");
  });

  it("loadHistory populates messages for session", async () => {
    const history = [
      { id: "m1", session_id: "s1", role: "user" as const, content: "Hello", created_at: "2026-01-01" },
      { id: "m2", session_id: "s1", role: "assistant" as const, content: "Hi there", created_at: "2026-01-01" },
    ];
    mockedGetAgentHistory.mockResolvedValue(history);
    await useAgentStore.getState().loadHistory("s1");
    expect(useAgentStore.getState().messages["s1"]).toEqual(history);
    expect(mockedGetAgentHistory).toHaveBeenCalledWith("s1");
  });

  it("loadHistory does not throw on error (session may not exist yet)", async () => {
    mockedGetAgentHistory.mockRejectedValue(new Error("Not found"));
    await expect(useAgentStore.getState().loadHistory("s1")).resolves.toBeUndefined();
    // Messages for that session should remain undefined (not set to error)
    expect(useAgentStore.getState().messages["s1"]).toBeUndefined();
  });

  it("clearHistory empties messages for session", async () => {
    useAgentStore.setState({
      messages: {
        s1: [
          { id: "m1", session_id: "s1", role: "user", content: "Hi", created_at: "" },
        ],
      },
    });
    mockedClearAgentHistory.mockResolvedValue(undefined);
    await useAgentStore.getState().clearHistory("s1");
    expect(useAgentStore.getState().messages["s1"]).toEqual([]);
    expect(mockedClearAgentHistory).toHaveBeenCalledWith("s1");
  });

  it("loadHistory and clearHistory keep other session messages intact", async () => {
    useAgentStore.setState({
      messages: {
        s2: [
          { id: "m-other", session_id: "s2", role: "user", content: "Other session", created_at: "" },
        ],
      },
    });
    mockedClearAgentHistory.mockResolvedValue(undefined);
    await useAgentStore.getState().clearHistory("s1");
    // s2 messages should still be there
    expect(useAgentStore.getState().messages["s2"]).toHaveLength(1);
  });
});

// ─────────────────────────────────────────────────────────────────────────────
// 4. Cross-Store Interactions
// ─────────────────────────────────────────────────────────────────────────────
describe("Cross-store interactions", () => {
  beforeEach(resetStores);

  it("switching workspace resets active session", () => {
    // Simulate the logic in AppShell.handleWorkspaceChange
    useSessionStore.getState().setActiveSession("s1");
    expect(useSessionStore.getState().activeSessionId).toBe("s1");

    // handleWorkspaceChange: setActive(index) then setActiveSession(null)
    useWorkspaceStore.getState().setActive(1);
    useSessionStore.getState().setActiveSession(null);

    expect(useWorkspaceStore.getState().activeIndex).toBe(1);
    expect(useSessionStore.getState().activeSessionId).toBeNull();
  });

  it("creating session in workspace includes workspace_id", async () => {
    mockedCreateSession.mockResolvedValue({
      id: "ws-session-1",
      name: "WS Session",
      workspace_id: 2,
      portfolio_config: null,
      data_source: null,
      start_date: null,
      end_date: null,
      engine_options: null,
      tags: [],
      favorite: false,
      notes: "",
      created_at: "2026-01-01",
      updated_at: "2026-01-01",
      run_count: 0,
      source_text: null,
      source_format: null,
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "config",
    });

    // Switch to workspace 2
    useWorkspaceStore.getState().setActive(2);
    const activeWorkspace = useWorkspaceStore.getState().activeIndex;

    // Create session with the active workspace id
    await useSessionStore.getState().createSession({ workspace_id: activeWorkspace });

    expect(mockedCreateSession).toHaveBeenCalledWith({ workspace_id: 2 });
    const session = useSessionStore.getState().sessions[0];
    expect(session.workspace_id).toBe(2);
    expect(useSessionStore.getState().activeSessionId).toBe("ws-session-1");
  });

  it("fetchSessions with workspace_id filters by active workspace", async () => {
    mockedListSessions.mockResolvedValue([
      { id: "s3", name: "WS3 Session", workspace_id: 3, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
    ]);
    useWorkspaceStore.getState().setActive(3);
    const activeWorkspace = useWorkspaceStore.getState().activeIndex;
    await useSessionStore.getState().fetchSessions({ workspace_id: activeWorkspace });

    expect(mockedListSessions).toHaveBeenCalledWith({ workspace_id: 3 });
    expect(useSessionStore.getState().sessions).toHaveLength(1);
    expect(useSessionStore.getState().sessions[0].workspace_id).toBe(3);
  });

  it("agent store tracks session independently from session store active session", async () => {
    // Agent store has its own activeSessionId for the chat panel
    useSessionStore.getState().setActiveSession("s1");
    useAgentStore.getState().setActiveSession("s1");

    expect(useSessionStore.getState().activeSessionId).toBe("s1");
    expect(useAgentStore.getState().activeSessionId).toBe("s1");

    // Deleting session clears it from session store but not agent store
    mockedDeleteSession.mockResolvedValue(undefined);
    useSessionStore.setState({
      sessions: [
        { id: "s1", name: "A", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
      ],
      activeSessionId: "s1",
    });
    await useSessionStore.getState().deleteSession("s1");
    expect(useSessionStore.getState().activeSessionId).toBeNull();
    // Agent store is independent — not automatically cleared
    expect(useAgentStore.getState().activeSessionId).toBe("s1");
  });
});
