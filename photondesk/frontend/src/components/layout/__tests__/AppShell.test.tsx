import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, within } from "@testing-library/react";
import { useEffect, forwardRef, useImperativeHandle } from "react";
import AppShell from "../AppShell";
import { useSessionStore } from "@/stores/sessionStore";
import { useShortcutStore } from "@/stores/shortcutStore";
import { createWorkingSessionDraft } from "@/utils/sessionSeeds";
import { GLOBAL_SCOPE, getScope, useCompareStore } from "@/stores/compareStore";

const { flexHandle } = vi.hoisted(() => ({
  flexHandle: {
    selectNextTab: vi.fn(),
    selectPrevTab: vi.fn(),
    addWelcomeTab: vi.fn(),
    addSessionTab: vi.fn(),
    addCompareTab: vi.fn(),
    addDataExplorerTab: vi.fn(),
    addLiveDashboardTab: vi.fn(),
    addRecentRunsTab: vi.fn(),
    addSweepResultsTab: vi.fn(),
    saveCurrentLayout: vi.fn(),
    resetToDefault: vi.fn(),
    updateTabName: vi.fn(),
  },
}));

vi.mock("@/stores/sessionStore", () => {
  const useSessionStore = Object.assign(vi.fn(), { getState: vi.fn() });
  return { useSessionStore };
});

vi.mock("@/stores/workspaceStore", () => ({
  useWorkspaceStore: vi.fn((selector?: (s: any) => unknown) => {
    const store = {
      names: ["Workspace 1", "Workspace 2", "Workspace 3", "Workspace 4"],
      layouts: [null, null, null, null],
      activeIndex: 0,
      loading: false,
      loaded: true,
      setActive: vi.fn(),
      renameWorkspace: vi.fn(),
      setWorkspaceLayout: vi.fn(),
      loadFromServer: vi.fn().mockResolvedValue(undefined),
      saveToServer: vi.fn().mockResolvedValue(undefined),
    };
    return selector ? selector(store) : store;
  }),
}));

const { agentStore } = vi.hoisted(() => ({
  agentStore: {
    messages: {},
    sending: false,
    activeSessionId: null,
    setActiveSession: vi.fn(),
    loadHistory: vi.fn(),
    sendMessage: vi.fn().mockResolvedValue([]),
    clearHistory: vi.fn().mockResolvedValue(undefined),
  },
}));

vi.mock("@/stores/agentStore", () => {
  const store = agentStore;
  return {
    useAgentStore: (selector?: (s: typeof store) => unknown) =>
      selector ? selector(store) : store,
  };
});

const { sweepStore } = vi.hoisted(() => ({
  sweepStore: {
    activeSweeps: {},
    sweepDetails: {},
    listSweeps: vi.fn().mockResolvedValue([]),
  },
}));

vi.mock("@/stores/sweepStore", () => {
  const store = sweepStore;
  return {
    useSweepStore: (selector?: (s: typeof store) => unknown) =>
      selector ? selector(store) : store,
  };
});

vi.mock("../FlexLayoutContainer", () => ({
  default: forwardRef<unknown, { onReady?: () => void }>(({ onReady }, ref) => {
    useImperativeHandle(ref, () => flexHandle, []);
    useEffect(() => {
      onReady?.();
    }, [onReady]);
    return <div data-testid="flex-layout">FlexLayout</div>;
  }),
  isValidLayoutModelJson: (value: unknown) => value != null,
  listSessionIdsInLayoutJson: () => [],
}));

const mockStore = vi.mocked(useSessionStore);

const makeState = (overrides: Record<string, unknown> = {}) => ({
  sessions: [],
  activeSessionId: null,
  loading: false,
  error: null,
  fetchSessions: vi.fn(),
  createSession: vi.fn().mockResolvedValue({ id: "new", name: null }),
  renameSession: vi.fn(),
  deleteSession: vi.fn(),
  cloneSession: vi.fn(),
  setActiveSession: vi.fn(),
  toggleFavorite: vi.fn(),
  bulkDeleteSessions: vi.fn(),
  ...overrides,
});

beforeEach(() => {
  vi.stubEnv("VITE_PHOTONDESK_EMBEDDED_AGENT", "on");
  vi.clearAllMocks();
  agentStore.activeSessionId = null;
  sweepStore.listSweeps.mockResolvedValue([]);
  useShortcutStore.getState().resetAll();
  const state = makeState();
  mockStore.getState.mockReturnValue(state);
  mockStore.mockImplementation((selector?: any) =>
    selector ? selector(state) : state,
  );
});

describe("AppShell", () => {
  it("Compare selected keeps every run across portfolios (B4)", () => {
    useCompareStore.getState().setRuns(GLOBAL_SCOPE, []);
    render(<AppShell />);
    const runs = [
      { sessionId: "s1", runId: "a1" },
      { sessionId: "s1", runId: "a2" },
      { sessionId: "s1", runId: "a3" },
      { sessionId: "s2", runId: "b1" },
      { sessionId: "s2", runId: "b2" },
    ];
    window.dispatchEvent(new CustomEvent("photondesk:compare-runs", { detail: { runs } }));
    expect(getScope(useCompareStore.getState(), GLOBAL_SCOPE).runs).toEqual(runs);
    expect(flexHandle.addCompareTab).toHaveBeenCalledTimes(1);
  });

  it("renders all four zones", () => {
    render(<AppShell />);
    expect(screen.getByTitle("Scripts")).toBeTruthy();
    expect(screen.getByTestId("flex-layout")).toBeTruthy();
  });

  it("keeps the optional copilot unavailable when server capability loading fails", () => {
    const state = makeState({
      activeSessionId: "s1",
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    render(<AppShell />);

    expect(agentStore.setActiveSession).not.toHaveBeenCalled();
  });

  it("command palette creates a working draft instead of an empty session", async () => {
    const createSession = vi.fn().mockResolvedValue({ id: "new", name: null });
    const state = makeState({
      activeSessionId: "existing",
      createSession,
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    render(<AppShell />);

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    fireEvent.click(await screen.findByText("New PTS Script"));

    expect(createSession).toHaveBeenCalledWith(createWorkingSessionDraft(0));
  });

  it("palette shows a live shortcut hint derived from the store", async () => {
    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });

    // Default workspace1 binding is alt+1 → "Alt+1".
    expect(await screen.findByText("Switch to Workspace 1")).toBeTruthy();
    expect(screen.getByText("Alt+1")).toBeTruthy();
  });

  it("'Go to script…' lists sessions and opens the chosen one", async () => {
    const setActiveSession = vi.fn();
    const state = makeState({
      activeSessionId: "s1",
      sessions: [
        { id: "s1", name: "Alpha Session", workspace_id: 0, run_count: 0, created_at: "", updated_at: "" },
        { id: "s2", name: "Beta Session", workspace_id: 0, run_count: 0, created_at: "", updated_at: "" },
      ],
      setActiveSession,
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });

    // The context command appears at the top level.
    fireEvent.click(await screen.findByText("Go to script…"));

    // Descends into the session list, then opening one invokes setActiveSession.
    fireEvent.click(await screen.findByText("Beta Session"));
    expect(setActiveSession).toHaveBeenCalledWith("s2");
  });

  it("toggles editor mode for the active session via the command palette (X1)", async () => {
    const state = makeState({
      activeSessionId: "s1",
      sessions: [
        { id: "s1", name: "Alpha", workspace_id: 0, run_count: 0, created_at: "", updated_at: "" },
      ],
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    const dispatched: CustomEvent[] = [];
    const listener = (e: Event) => dispatched.push(e as CustomEvent);
    window.addEventListener("photondesk:toggle-editor-mode", listener as EventListener);

    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    fireEvent.click(await screen.findByText(/Toggle Editor Mode/i));

    await vi.waitFor(() => {
      expect(dispatched.length).toBeGreaterThan(0);
    });
    expect(dispatched[0].detail).toEqual({ sessionId: "s1" });
    window.removeEventListener("photondesk:toggle-editor-mode", listener as EventListener);
  });

  it("hides the editor-mode toggle command when there is no active session (X1)", async () => {
    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    await screen.findByText("New PTS Script");
    expect(screen.queryByText(/Toggle Editor Mode/i)).toBeNull();
  });

  it("opens the keyboard cheatsheet on '?' and lists live bindings", async () => {
    render(<AppShell />);
    fireEvent.keyDown(window, { key: "?", shiftKey: true });

    const dialog = await screen.findByRole("dialog", { name: /keyboard shortcuts/i });
    // Scope to the cheatsheet dialog (the persistent footer also lists Next Tab).
    expect(within(dialog).getByText("Command Palette")).toBeTruthy();
    expect(within(dialog).getByText("Next Tab")).toBeTruthy();
  });

  it("reopens Getting Started from the command palette (X2)", async () => {
    render(<AppShell />);
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    fireEvent.click(await screen.findByText("Help: Getting Started"));
    expect(flexHandle.addWelcomeTab).toHaveBeenCalledTimes(1);
  });

  it("renders the persistent shortcut footer and reopens Getting Started from it (X2)", () => {
    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: /getting started/i }));
    expect(flexHandle.addWelcomeTab).toHaveBeenCalledTimes(1);
  });

  it("opens the keyboard cheatsheet from the footer Shortcuts affordance (X2)", async () => {
    render(<AppShell />);
    fireEvent.click(screen.getByRole("button", { name: /shortcuts/i }));
    expect(await screen.findByRole("dialog", { name: /keyboard shortcuts/i })).toBeTruthy();
  });

  // --- X11: sweeps on the command/keyboard surface ---

  it("lists the active session's sweeps from the palette and opens the chosen one (X11)", async () => {
    sweepStore.listSweeps.mockResolvedValue([
      { id: "swABC123", session_id: "s1", status: "completed", total_runs: 3, completed_runs: 3, failed_runs: 0, created_at: "2026-06-15T00:00:00Z", updated_at: "2026-06-15T00:00:00Z" },
    ]);
    const state = makeState({
      activeSessionId: "s1",
      sessions: [
        { id: "s1", name: "Alpha", workspace_id: 0, run_count: 0, created_at: "", updated_at: "" },
      ],
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    render(<AppShell />);
    // The sweeps for the active session are loaded into the palette.
    await vi.waitFor(() => expect(sweepStore.listSweeps).toHaveBeenCalledWith("s1"));

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    fireEvent.click(await screen.findByText(/Open Sweep Results/i));

    // Descends into the sweep list; selecting one opens the sweep results tab.
    fireEvent.click(await screen.findByText(/swABC1/i));
    expect(flexHandle.addSweepResultsTab).toHaveBeenCalledWith("s1", "swABC123");
  });

  it("hides the Open Sweep Results command when the active session has no sweeps (X11)", async () => {
    sweepStore.listSweeps.mockResolvedValue([]);
    const state = makeState({
      activeSessionId: "s1",
      sessions: [
        { id: "s1", name: "Alpha", workspace_id: 0, run_count: 0, created_at: "", updated_at: "" },
      ],
    });
    mockStore.getState.mockReturnValue(state);
    mockStore.mockImplementation((selector?: any) =>
      selector ? selector(state) : state,
    );

    render(<AppShell />);
    await vi.waitFor(() => expect(sweepStore.listSweeps).toHaveBeenCalledWith("s1"));

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    await screen.findByText("New PTS Script");
    expect(screen.queryByText(/Open Sweep Results/i)).toBeNull();
  });
});
