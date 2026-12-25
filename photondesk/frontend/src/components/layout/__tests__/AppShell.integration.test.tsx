// frontend/src/components/layout/__tests__/AppShell.integration.test.tsx
//
// Integration test: AppShell rendered with real Zustand stores, mocked API
// only.  happy-dom cannot render flexlayout-react so we stub it out.

import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useEffect } from "react";

// ── API mocks (must be hoisted before any store imports) ──────────────────────
vi.mock("@/api/sessions", () => ({
  listSessions: vi.fn().mockResolvedValue([]),
  createSession: vi.fn(),
  getSession: vi.fn(),
  updateSession: vi.fn(),
  deleteSession: vi.fn(),
  cloneSession: vi.fn(),
}));

const checkHealth = vi.hoisted(() => vi.fn().mockResolvedValue({ status: "ok", version: "1", live_routes: true }));
vi.mock("@/api/client", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/client")>()),
  checkHealth,
}));
// The live server does not answer: the Live entry stays, and its view offers Retry.
vi.mock("@/api/live", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/api/live")>()),
  listDaemons: vi.fn().mockResolvedValue([{ name: "main", url: "http://127.0.0.1:8770", photonoms: false }]),
  getDaemonStatus: vi.fn().mockResolvedValue({ available: false }),
}));
vi.mock("@/api/workspaces", () => ({
  getWorkspaces: vi.fn().mockResolvedValue([
    { workspace_id: 0, name: "W1", layout_json: null, updated_at: null },
    { workspace_id: 1, name: "W2", layout_json: null, updated_at: null },
    { workspace_id: 2, name: "W3", layout_json: null, updated_at: null },
    { workspace_id: 3, name: "W4", layout_json: null, updated_at: null },
  ]),
  saveWorkspaces: vi.fn(),
}));

vi.mock("@/api/data", () => ({
  listDatasets: vi.fn().mockResolvedValue([]),
}));

vi.mock("@/api/library", () => ({
  listRoots: vi.fn().mockResolvedValue([]),
  browseRoot: vi.fn().mockResolvedValue(null),
  loadFile: vi.fn().mockResolvedValue(null),
  addRoot: vi.fn().mockResolvedValue(null),
  starterScript: vi.fn(),
  sessionForFile: vi.fn().mockResolvedValue(null),
  getDefaultRoot: vi.fn().mockResolvedValue({ path: "/scripts", root: null }),
}));

vi.mock("@/api/agent", () => ({
  sendAgentMessage: vi.fn(),
  getAgentHistory: vi.fn().mockResolvedValue([]),
  clearAgentHistory: vi.fn(),
  getEmbeddedAgentCapability: vi.fn().mockResolvedValue({
    status: "disabled",
    reason_code: "EMBEDDED_AGENT_DISABLED",
    provider: null,
    model: null,
  }),
}));

// ── flexlayout-react cannot be rendered in happy-dom ─────────────────────────
vi.mock("../FlexLayoutContainer", () => ({
  default: vi.fn().mockImplementation(({ onReady }: { onReady?: () => void }) => {
    useEffect(() => {
      onReady?.();
    }, [onReady]);
    return <div data-testid="flex-layout">FlexLayout</div>;
  }),
  isValidLayoutModelJson: (value: unknown) => value != null,
  listSessionIdsInLayoutJson: (value: Record<string, unknown> | null) => {
    const ids: string[] = [];
    const visit = (node: unknown) => {
      if (!node || typeof node !== "object") {
        return;
      }
      const record = node as Record<string, unknown>;
      if (
        record.type === "tab"
        && record.config
        && typeof record.config === "object"
        && (record.config as Record<string, unknown>).type === "session"
        && typeof (record.config as Record<string, unknown>).sessionId === "string"
      ) {
        ids.push((record.config as Record<string, string>).sessionId);
      }
      const children = Array.isArray(record.children) ? record.children : [];
      children.forEach(visit);
    };
    if (value && typeof value === "object") {
      visit((value as Record<string, unknown>).layout);
    }
    return ids;
  },
}));

// ── AgentPanel uses a selector that returns new [] refs when sessionId is null,
//    causing happy-dom's useSyncExternalStore to infinite-loop. Stub it out
//    since this test file focuses on session/workspace store integration.
vi.mock("../AgentPanel", () => ({
  default: vi.fn().mockImplementation(() => (
    <div data-testid="agent-panel-stub" />
  )),
}));

import { useSessionStore } from "@/stores/sessionStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import { useAgentStore } from "@/stores/agentStore";
import * as sessionsApi from "@/api/sessions";
import * as workspacesApi from "@/api/workspaces";
import * as agentApi from "@/api/agent";
import * as libraryApi from "@/api/library";
import { createWorkingSessionDraft } from "@/utils/sessionSeeds";
import AppShell from "../AppShell";

// The first-run script the backend writes in the default scripts folder.
const STARTER = {
  portfolio_config: null,
  source_text: "Settings:\n    DataFile: demo_data/demo_daily.csv\n",
  source_format: "rts" as const,
  origin_path: "/home/me/PhotonTest/scripts/first_strategy.rts",
  origin_file: null,
  metadata: { title: "first_strategy", description: "", strategy_count: 0, file_path: "first_strategy.rts" },
};
const STARTER_SESSION = {
  name: "first_strategy",
  workspace_id: 0,
  source_text: STARTER.source_text,
  source_format: "rts",
  source_origin: "source",
  origin_path: STARTER.origin_path,
  origin_file: null,
  tags: ["rts"],
};

beforeEach(() => {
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
  vi.mocked(libraryApi.starterScript).mockResolvedValue(STARTER);
  // Re-apply default mock values after clearAllMocks
  vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
    if (params?.workspace_id != null) {
      return [];
    }
    return [];
  });
  vi.mocked(sessionsApi.createSession).mockResolvedValue({
    id: "s-new",
    name: null,
    workspace_id: 0,
    portfolio_config: null,
    data_source: null,
    start_date: null,
    end_date: null,
    engine_options: null,
    tags: [],
    favorite: false,
    notes: "",
    created_at: "",
    updated_at: "",
    run_count: 0,
    source_text: null,
    source_format: null,
    source_sync_status: "synced",
    source_diagnostics: [],
    source_origin: "config",
  });
  vi.mocked(sessionsApi.getSession).mockResolvedValue({
    id: "s-new",
    name: "MomentumDemo",
    workspace_id: 0,
    portfolio_config: null,
    data_source: "demo_etf",
    start_date: null,
    end_date: null,
    engine_options: null,
    tags: [],
    favorite: false,
    notes: "",
    created_at: "",
    updated_at: "",
    run_count: 0,
    source_text: null,
    source_format: null,
    source_sync_status: "synced",
    source_diagnostics: [],
    source_origin: "config",
  });
  vi.mocked(workspacesApi.getWorkspaces).mockResolvedValue([
    { workspace_id: 0, name: "W1", layout_json: null, updated_at: null },
    { workspace_id: 1, name: "W2", layout_json: null, updated_at: null },
    { workspace_id: 2, name: "W3", layout_json: null, updated_at: null },
    { workspace_id: 3, name: "W4", layout_json: null, updated_at: null },
  ]);
});

function expandSidebar() {
  fireEvent.click(screen.getByTitle("Scripts"));
}

describe("AppShell integration (real stores, mocked API)", () => {
  afterEach(() => {
    vi.unstubAllEnvs();
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: true });
  });

  it("keeps Open Live Trading and the Live button while the live server does not answer", async () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", undefined);
    render(<AppShell />);

    fireEvent(window, new CustomEvent("photondesk:open-palette"));

    expect(await screen.findByText("Open Live Trading")).toBeTruthy();
    expect(screen.getByTitle("Live Trading")).toBeTruthy();
  });

  it("omits Open Live Trading and the Live button in a copy without the live part", async () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", undefined);
    checkHealth.mockResolvedValue({ status: "ok", version: "1", live_routes: false });
    render(<AppShell />);
    await waitFor(() => expect(checkHealth).toHaveBeenCalled());

    fireEvent(window, new CustomEvent("photondesk:open-palette"));

    expect(await screen.findByText("Open Reconciliation (RealTest files)")).toBeTruthy();
    expect(screen.queryByText("Open Live Trading")).toBeNull();
    expect(screen.queryByTitle("Live Trading")).toBeNull();
  });

  it("omits Open Live Trading from the command palette when explicitly disabled", async () => {
    vi.stubEnv("VITE_PHOTONDESK_LIVE", "off");
    render(<AppShell />);

    fireEvent(window, new CustomEvent("photondesk:open-palette"));

    expect(screen.queryByText("Open Live Trading")).toBeNull();
  });

  it("exposes the docked copilot only when the server capability is ready", async () => {
    vi.mocked(agentApi.getEmbeddedAgentCapability).mockResolvedValueOnce({
      status: "ready",
      reason_code: "READY",
      provider: "local",
      model: "test-model",
    });

    render(<AppShell />);

    expect(await screen.findByTestId("agent-panel-stub")).toBeTruthy();
  });

  it("renders without crashing", () => {
    render(<AppShell />);
    expect(screen.getByTestId("flex-layout")).toBeTruthy();
  });

  it("shows the workbench sidebar sections in sessions mode", () => {
    render(<AppShell />);
    expandSidebar();
    // Scope to the sidebar panel heading — the activity bar also labels its
    // mode icon "Sessions" (X2), so a plain text query would be ambiguous.
    expect(screen.getByRole("heading", { name: "Scripts" })).toBeTruthy();
    expect(screen.getByText("+ New")).toBeTruthy();
  });

  it("creates a blank portfolio test from the New menu", async () => {
    render(<AppShell />);
    expandSidebar();

    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Blank PTS Script"));

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.createSession)).toHaveBeenCalledWith(createWorkingSessionDraft(0));
    });
  });

  it("opens the Template Gallery when Browse Templates is clicked from New menu", async () => {
    render(<AppShell />);
    expandSidebar();

    const events: CustomEvent[] = [];
    const listener = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:open-template-gallery", listener as EventListener);

    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Browse Templates"));

    await waitFor(() => {
      expect(events.length).toBeGreaterThan(0);
    });
    window.removeEventListener("photondesk:open-template-gallery", listener as EventListener);
  });

  it("creates a session from a template when photondesk:create-from-template fires (gallery Use)", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(screen.getByTestId("flex-layout")).toBeTruthy();
    });
    vi.mocked(sessionsApi.createSession).mockClear();

    window.dispatchEvent(
      new CustomEvent("photondesk:create-from-template", {
        detail: { templateId: "rsi-mean-reversion" },
      }),
    );

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.createSession)).toHaveBeenCalledTimes(1);
    });
    const payload = vi.mocked(sessionsApi.createSession).mock.calls[0]?.[0];
    expect(payload?.name).toBe("MeanReversionRSILong");
    expect(payload?.workspace_id).toBe(0);
  });

  it("opens a file of the user's own folders from the command palette", async () => {
    vi.mocked(libraryApi.listRoots).mockResolvedValue([
      { id: "r1", label: "Scripts", path: "/scripts", builtin: false, accessible: true },
      { id: "builtin-rts", label: "RTS Examples", path: "/examples", builtin: true, accessible: true },
    ]);
    vi.mocked(libraryApi.browseRoot).mockResolvedValue({
      name: "", path: "", type: "dir", children: [{ name: "mine.rts", path: "mine.rts", type: "file" }],
    });
    vi.mocked(libraryApi.loadFile).mockResolvedValue(STARTER);
    render(<AppShell />);
    window.dispatchEvent(new CustomEvent("photondesk:open-palette"));
    fireEvent.click(await screen.findByText("Open file…"));
    fireEvent.click(await screen.findByText("mine.rts"));
    await waitFor(() => expect(libraryApi.loadFile).toHaveBeenCalledWith("r1", "mine.rts"));
    expect(libraryApi.browseRoot).toHaveBeenCalledTimes(1); // the examples stay in the Library
  });

  it.each(["/home/me/elsewhere/mine.rts", '"C:\\scripts\\mine.rts"'])("opens a script outside the library by its pasted path: %s", async (pasted) => {
    vi.mocked(libraryApi.listRoots).mockResolvedValue([]);
    vi.mocked(libraryApi.loadFile).mockResolvedValue(STARTER);
    render(<AppShell />);
    window.dispatchEvent(new CustomEvent("photondesk:open-palette"));
    fireEvent.click(await screen.findByText("Open file…"));
    fireEvent.change(screen.getByPlaceholderText("Open file…..."), { target: { value: pasted } });
    fireEvent.click(await screen.findByText("Open this file"));
    await waitFor(() => expect(libraryApi.loadFile).toHaveBeenCalledWith(null, pasted.replaceAll('"', "")));
  });

  it("switches to library sidebar when Browse Library is clicked from New menu", async () => {
    render(<AppShell />);
    expandSidebar();

    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Browse Library"));

    await waitFor(() => {
      // Scope to the library panel heading — the activity bar also labels its
      // mode icon "Library" (X2).
      expect(screen.getByRole("heading", { name: "Library" })).toBeTruthy();
    });
  });

  it("duplicates the current session from the New menu", async () => {
    useSessionStore.setState({
      sessions: [
        {
          id: "s1",
          name: "Current Work",
          workspace_id: 0,
          run_count: 1,
          notes: "",
          last_sharpe: 1.1,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ],
      activeSessionId: "s1",
      loading: false,
      error: null,
    });
    vi.mocked(sessionsApi.listSessions).mockResolvedValue([
      {
        id: "s1",
        name: "Current Work",
        workspace_id: 0,
        run_count: 1,
        notes: "",
        last_sharpe: 1.1,
        tags: [],
        favorite: false,
        created_at: "",
        updated_at: "",
      },
    ]);
    vi.mocked(sessionsApi.cloneSession).mockResolvedValue({
      id: "s2",
      name: "Current Work Copy",
      workspace_id: 0,
      portfolio_config: null,
      data_source: "demo_etf",
      start_date: null,
      end_date: null,
      engine_options: null,
      tags: [],
      favorite: false,
      notes: "",
      created_at: "",
      updated_at: "",
      run_count: 0,
      source_text: null,
      source_format: null,
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "config",
    });
    vi.mocked(sessionsApi.getSession).mockResolvedValue({
      id: "s1",
      name: "Current Work",
      workspace_id: 0,
      portfolio_config: null,
      data_source: "demo_etf",
      start_date: null,
      end_date: null,
      engine_options: null,
      tags: [],
      favorite: false,
      notes: "",
      created_at: "",
      updated_at: "",
      run_count: 1,
      source_text: null,
      source_format: null,
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "config",
    });

    render(<AppShell />);
    expandSidebar();

    await waitFor(() => {
      expect(screen.getByText("Current Work")).toBeTruthy(); // session name in list
    });

    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Duplicate Current"));

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.cloneSession)).toHaveBeenCalledWith("s1");
    });
  });

  it("opens the first-run RTS script only when the installation has no sessions anywhere", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith();
    });
    await waitFor(() => {
      expect(vi.mocked(sessionsApi.createSession)).toHaveBeenCalledWith(STARTER_SESSION);
    });
    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s-new");
    });
  });

  it("leaves a link to a Live book in front on the very first start, and opens the script on the next one", async () => {
    window.history.replaceState({}, "", "/?view=live&deployment=d1&tab=today");
    try {
      const first = render(<AppShell />);
      await waitFor(() => expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith({ workspace_id: 0 }));
      await act(() => new Promise((done) => setTimeout(done, 100)));
      expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
      first.unmount();
    } finally {
      window.history.replaceState({}, "", "/");
    }
    render(<AppShell />);
    await waitFor(() => expect(vi.mocked(sessionsApi.createSession)).toHaveBeenCalledWith(STARTER_SESSION));
  });

  it("does not seed the demo when any prior session exists elsewhere in the installation", async () => {
    vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
      if (params?.workspace_id != null) {
        return [];
      }
      return [
        {
          id: "existing",
          name: "Existing Session",
          workspace_id: 3,
          run_count: 4,
          notes: "",
          last_sharpe: 1.2,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ];
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith();
    });

    expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
    expect(useSessionStore.getState().activeSessionId).toBeNull();
  });

  it("still seeds the first-launch demo when stale session focus exists but no sessions remain", async () => {
    useSessionStore.setState({
      sessions: [],
      activeSessionId: "stale-session",
      loading: false,
      error: null,
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith();
    });
    await waitFor(() => {
      expect(vi.mocked(sessionsApi.createSession)).toHaveBeenCalledWith(STARTER_SESSION);
    });
    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s-new");
    });
  });

  it("does not probe or seed a demo for an empty secondary workspace", async () => {
    useWorkspaceStore.setState({
      activeIndex: 1,
      names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
      layouts: [null, null, null, null],
      loading: false,
      loaded: true,
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith({ workspace_id: 1 });
    });

    expect(vi.mocked(sessionsApi.listSessions)).not.toHaveBeenCalledWith();
    expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
  });

  it("reopens the first session when a saved workspace layout has no session tabs", async () => {
    const savedLayout = {
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            selected: 0,
            children: [{ type: "tab", name: "Compare", component: "compare", config: { type: "compare" } }],
          },
        ],
      },
    };
    useWorkspaceStore.setState({
      activeIndex: 0,
      names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
      layouts: [savedLayout, null, null, null],
      loading: false,
      loaded: true,
    });
    vi.mocked(workspacesApi.getWorkspaces).mockResolvedValue([
      { workspace_id: 0, name: "W1", layout_json: savedLayout, updated_at: null },
      { workspace_id: 1, name: "W2", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "W3", layout_json: null, updated_at: null },
      { workspace_id: 3, name: "W4", layout_json: null, updated_at: null },
    ]);
    vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
      if (params?.workspace_id != null) {
        return [
          {
            id: "s1",
            name: "Existing Session",
            workspace_id: 0,
            run_count: 2,
            notes: "",
            last_sharpe: 1.1,
            tags: [],
            favorite: false,
            created_at: "",
            updated_at: "",
          },
        ];
      }
      return [
        {
          id: "s1",
          name: "Existing Session",
          workspace_id: 0,
          run_count: 2,
          notes: "",
          last_sharpe: 1.1,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ];
    });

    render(<AppShell />);
    expandSidebar();

    await waitFor(() => {
      expect(screen.getAllByText("Existing Session").length).toBeGreaterThan(0);
    });

    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s1");
    });
    expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
  });

  it("reopens the first valid session when persisted focus points to a deleted session", async () => {
    useSessionStore.setState({
      sessions: [],
      activeSessionId: "stale-session",
      loading: false,
      error: null,
    });
    vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
      if (params?.workspace_id != null) {
        return [
          {
            id: "s1",
            name: "Recovered Session",
            workspace_id: 0,
            run_count: 0,
            notes: "",
            last_sharpe: null,
            tags: [],
            favorite: false,
            created_at: "",
            updated_at: "",
          },
        ];
      }
      return [
        {
          id: "s1",
          name: "Recovered Session",
          workspace_id: 0,
          run_count: 0,
          notes: "",
          last_sharpe: null,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ];
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s1");
    });
    expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
  });

  it("opens the first valid session when a saved layout only references deleted sessions", async () => {
    const staleLayout = {
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            selected: 0,
            children: [
              {
                type: "tab",
                name: "Deleted Session",
                component: "session",
                config: { type: "session", sessionId: "stale-session" },
              },
            ],
          },
        ],
      },
    };
    useWorkspaceStore.setState({
      activeIndex: 0,
      names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
      layouts: [staleLayout, null, null, null],
      loading: false,
      loaded: true,
    });
    vi.mocked(workspacesApi.getWorkspaces).mockResolvedValue([
      { workspace_id: 0, name: "W1", layout_json: staleLayout, updated_at: null },
      { workspace_id: 1, name: "W2", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "W3", layout_json: null, updated_at: null },
      { workspace_id: 3, name: "W4", layout_json: null, updated_at: null },
    ]);
    vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
      if (params?.workspace_id != null) {
        return [
          {
            id: "s1",
            name: "Recovered Session",
            workspace_id: 0,
            run_count: 0,
            notes: "",
            last_sharpe: null,
            tags: [],
            favorite: false,
            created_at: "",
            updated_at: "",
          },
        ];
      }
      return [
        {
          id: "s1",
          name: "Recovered Session",
          workspace_id: 0,
          run_count: 0,
          notes: "",
          last_sharpe: null,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ];
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s1");
    });
    expect(vi.mocked(sessionsApi.createSession)).not.toHaveBeenCalled();
  });

  it("prefers stale local layout state over server layout when deciding whether to auto-open a session", async () => {
    const serverLayout = {
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            selected: 0,
            children: [
              {
                type: "tab",
                name: "Recovered Session",
                component: "session",
                config: { type: "session", sessionId: "s1" },
              },
            ],
          },
        ],
      },
    };
    localStorage.setItem("flexlayout:workspace-0", JSON.stringify({
      layout: {
        type: "row",
        children: [
          {
            type: "tabset",
            selected: 0,
            children: [
              { type: "tab", name: "Welcome", component: "welcome", config: { type: "welcome" } },
            ],
          },
        ],
      },
    }));
    useWorkspaceStore.setState({
      activeIndex: 0,
      names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
      layouts: [serverLayout, null, null, null],
      loading: false,
      loaded: true,
    });
    vi.mocked(workspacesApi.getWorkspaces).mockResolvedValue([
      { workspace_id: 0, name: "W1", layout_json: serverLayout, updated_at: null },
      { workspace_id: 1, name: "W2", layout_json: null, updated_at: null },
      { workspace_id: 2, name: "W3", layout_json: null, updated_at: null },
      { workspace_id: 3, name: "W4", layout_json: null, updated_at: null },
    ]);
    vi.mocked(sessionsApi.listSessions).mockImplementation(async (params) => {
      if (params?.workspace_id != null) {
        return [
          {
            id: "s1",
            name: "Recovered Session",
            workspace_id: 0,
            run_count: 0,
            notes: "",
            last_sharpe: null,
            tags: [],
            favorite: false,
            created_at: "",
            updated_at: "",
          },
        ];
      }
      return [
        {
          id: "s1",
          name: "Recovered Session",
          workspace_id: 0,
          run_count: 0,
          notes: "",
          last_sharpe: null,
          tags: [],
          favorite: false,
          created_at: "",
          updated_at: "",
        },
      ];
    });

    render(<AppShell />);

    await waitFor(() => {
      expect(useSessionStore.getState().activeSessionId).toBe("s1");
    });
  });

  it("ActivityBar shows 4 workspace buttons", () => {
    render(<AppShell />);
    // Workspace buttons are numbered 1-4
    const buttons = screen.getAllByRole("button");
    const workspaceButtons = buttons.filter(
      (b) => /^[1-4]$/.test(b.textContent?.trim() ?? ""),
    );
    expect(workspaceButtons).toHaveLength(4);
  });

  it("calls getWorkspaces on mount", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(vi.mocked(workspacesApi.getWorkspaces)).toHaveBeenCalled();
    });
  });

  it("calls listSessions on mount for active workspace", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(vi.mocked(sessionsApi.listSessions)).toHaveBeenCalledWith({ workspace_id: 0 });
    });
  });

  it("workspace names from API populate ActivityBar button titles", async () => {
    render(<AppShell />);
    await waitFor(() => {
      // After loadFromServer, workspace names should update in the store
      const { names } = useWorkspaceStore.getState();
      expect(names).toEqual(["W1", "W2", "W3", "W4"]);
    });
  });

  it("re-dispatches photondesk:select-run when an open-session event carries a runId (open-at-run)", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(screen.getByTestId("flex-layout")).toBeTruthy();
    });

    const events: CustomEvent[] = [];
    const listener = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:select-run", listener as EventListener);

    window.dispatchEvent(
      new CustomEvent("photondesk:open-session", {
        detail: { sessionId: "s1", name: "Alpha", runId: "run-42" },
      }),
    );

    await waitFor(() => {
      expect(events.length).toBeGreaterThan(0);
    });
    expect(events[0].detail).toMatchObject({ sessionId: "s1", runId: "run-42" });
    window.removeEventListener("photondesk:select-run", listener as EventListener);
  });

  it("does NOT dispatch photondesk:select-run when open-session has no runId", async () => {
    render(<AppShell />);
    await waitFor(() => {
      expect(screen.getByTestId("flex-layout")).toBeTruthy();
    });

    const events: CustomEvent[] = [];
    const listener = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:select-run", listener as EventListener);

    window.dispatchEvent(
      new CustomEvent("photondesk:open-session", {
        detail: { sessionId: "s1", name: "Alpha" },
      }),
    );

    // Give any scheduled frame a chance to run, then assert nothing fired.
    await new Promise((r) => requestAnimationFrame(() => r(null)));
    await new Promise((r) => requestAnimationFrame(() => r(null)));
    expect(events).toHaveLength(0);
    window.removeEventListener("photondesk:select-run", listener as EventListener);
  });

  it("shows sessions from API when populated", async () => {
    vi.mocked(sessionsApi.listSessions).mockResolvedValue([
      {
        id: "s1",
        name: "Momentum Strategy",
        workspace_id: 0,
        run_count: 5,
        last_sharpe: 1.8,
        created_at: "",
        updated_at: "",
        notes: "",
        tags: [],
        favorite: false,
      },
    ]);
    render(<AppShell />);
    expandSidebar();
    await waitFor(() => {
      expect(screen.getAllByText("Momentum Strategy").length).toBeGreaterThanOrEqual(1);
    });
  });
});
