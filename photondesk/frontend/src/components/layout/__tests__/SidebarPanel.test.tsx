import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import SidebarPanel from "../SidebarPanel";
import { useSessionStore } from "@/stores/sessionStore";

vi.mock("@/stores/sessionStore", () => ({
  useSessionStore: vi.fn(),
}));

const EMPTY_PAGE = { dir: "/abs/data", parent: null, dirs: [], files: [], total: 0, offset: 0, limit: 100 };

vi.mock("@/api/data", () => ({
  browseCatalog: vi.fn(),
}));

import * as dataApi from "@/api/data";
import * as libraryApi from "@/api/library";
const mockBrowseCatalog = vi.mocked(dataApi.browseCatalog);

vi.mock("@/api/library", () => ({
  listRoots: vi.fn().mockResolvedValue([]),
  browseRoot: vi.fn().mockResolvedValue(null),
  loadFile: vi.fn().mockResolvedValue(null),
  addRoot: vi.fn().mockResolvedValue(null),
  getDefaultRoot: vi.fn(),
  sessionForFile: vi.fn(),
}));

const mockStore = vi.mocked(useSessionStore);

const baseMockState = {
  sessions: [],
  activeSessionId: null,
  loading: false,
  error: null,
  fetchSessions: vi.fn(),
  createSession: vi.fn(),
  renameSession: vi.fn(),
  deleteSession: vi.fn(),
  cloneSession: vi.fn(),
  setActiveSession: vi.fn(),
  toggleFavorite: vi.fn(),
  bulkDeleteSessions: vi.fn(),
};

const defaultProps = {
  collapsed: false,
  onOpenSession: vi.fn(),
  onOpenCompare: vi.fn(),
  onRunCurrent: vi.fn(),
  onOpenDataExplorer: vi.fn(),
  activeWorkspace: 0,
  sessions: [],
  loading: false,
  activeSessionId: null,
  currentDataSource: null,
  onCreateBlank: vi.fn(),
  onCreateFromTemplate: vi.fn(),
  onDuplicateCurrent: vi.fn(),
};

beforeEach(() => {
  vi.clearAllMocks();
  mockStore.mockReturnValue(baseMockState);
  mockBrowseCatalog.mockResolvedValue(EMPTY_PAGE);
  vi.mocked(libraryApi.getDefaultRoot).mockResolvedValue({ path: "/me/scripts", root: null });
});

describe("SidebarPanel — sessions mode", () => {
  it.each([["/me/scripts/dip.rts", true], [null, false]])("says what Delete takes away (file %s)", (origin_path, file) => {
    const session = { id: "s1", name: "Dip", run_count: 2, tags: [], favorite: false, origin_path };
    render(<SidebarPanel mode="sessions" {...defaultProps} sessions={[session] as never} />);
    fireEvent.contextMenu(screen.getByText("Dip"));
    fireEvent.click(screen.getByText("Delete"));
    expect(screen.getByText(/Its runs and notes are deleted for good/)).toBeTruthy();
    expect(screen.queryByText(/The script file itself stays/) !== null).toBe(file);
  });

  it("shows the workbench sections when no sessions", () => {
    render(<SidebarPanel mode="sessions" {...defaultProps} />);
    expect(screen.getByText("Scripts")).toBeTruthy();
    expect(screen.getByText("+ New")).toBeTruthy();
  });

  it("renders session list items", () => {
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        sessions={[
          { id: "s1", name: "RSI Strategy", workspace_id: 0, run_count: 3, last_sharpe: 1.42, created_at: "2020-01-01T00:00:00.000Z", updated_at: "2020-06-01T12:00:00.000Z", notes: "", tags: [], favorite: false },
          { id: "s2", name: null, workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "2020-01-01T00:00:00.000Z", updated_at: "2020-06-01T12:00:00.000Z", notes: "", tags: [], favorite: false },
        ]}
      />,
    );
    expect(screen.getByText("RSI Strategy")).toBeTruthy();
    expect(screen.getByText("Untitled script")).toBeTruthy();
    expect(screen.getByText(/#3 · S: 1\.42/)).toBeTruthy();
  });

  it("lists the files of the scripts folder that are not open yet, and opens one", async () => {
    const root = { id: "r1", label: "Scripts", path: "/me/scripts", builtin: false, accessible: true };
    vi.mocked(libraryApi.getDefaultRoot).mockResolvedValue({ path: root.path, root });
    vi.mocked(libraryApi.browseRoot).mockResolvedValue({
      name: "", path: "", type: "dir",
      children: [
        { name: "examples", path: "examples", type: "dir", children: [{ name: "b.rts", path: "examples/b.rts", type: "file" }] },
        { name: "open.rts", path: "open.rts", type: "file" },
        { name: "mine.rts", path: "mine.rts", type: "file" },
      ],
    });
    vi.mocked(libraryApi.loadFile).mockRejectedValue(new Error('404: {"detail":"File not found: mine.rts"}'));
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        sessions={[{ id: "s1", name: "open", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "2020-01-01T00:00:00.000Z", updated_at: "2020-06-01T12:00:00.000Z", notes: "", tags: [], favorite: false, origin_path: "/me/scripts/open.rts" }]}
      />,
    );
    fireEvent.click(await screen.findByText("mine.rts"));
    expect(screen.getByText("examples/b.rts")).toBeTruthy();
    expect(screen.queryByText("open.rts")).toBeNull();
    expect(libraryApi.loadFile).toHaveBeenCalledWith("r1", "mine.rts");
    expect((await screen.findByRole("alert")).textContent).toBe("Could not open mine.rts: File not found: mine.rts");
  });

  it("highlights active session", () => {
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        sessions={[
          { id: "s1", name: "Active One", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
        activeSessionId="s1"
      />,
    );
    const item = screen.getByText("Active One").closest("[data-session-id]");
    expect(item?.getAttribute("data-active")).toBe("true");
  });

  it("calls onOpenSession when session clicked", () => {
    const onOpen = vi.fn();
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onOpenSession={onOpen}
        sessions={[
          { id: "s1", name: "Click Me", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );
    fireEvent.click(screen.getByText("Click Me"));
    expect(onOpen).toHaveBeenCalledWith("s1", "Click Me");
  });

  it("calls onOpenSession with Untitled for unnamed sessions", () => {
    const onOpen = vi.fn();
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onOpenSession={onOpen}
        sessions={[
          { id: "s1", name: null, workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );
    fireEvent.click(screen.getByText("Untitled script"));
    expect(onOpen).toHaveBeenCalledWith("s1", "Untitled script");
  });

  it("each script name is a real button the keyboard reaches (G4)", () => {
    const onOpen = vi.fn();
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onOpenSession={onOpen}
        sessions={[
          { id: "s1", name: "Trend", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );
    const button = screen.getByRole("button", { name: "Trend" });
    button.focus();
    expect(document.activeElement).toBe(button);
    // Enter or Space on a button is a click, which opens the script.
    fireEvent.click(button);
    expect(onOpen).toHaveBeenCalledWith("s1", "Trend");
  });

  it("shows the current data source in Current Work", () => {
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        activeSessionId="s1"
        currentDataSource="demo_etf"
        sessions={[
          { id: "s1", name: "Current Work", workspace_id: 0, run_count: 2, last_sharpe: 1.25, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );

    // Data source info was moved out of the sidebar — just check session renders
    expect(screen.getByText("Current Work")).toBeTruthy();
  });

  it("does not render stale store sessions when visible sessions are empty", () => {
    mockStore.mockReturnValue({
      ...baseMockState,
      sessions: [
        { id: "stale", name: "Stale Session", workspace_id: 0, run_count: 1, last_sharpe: 0.5, created_at: "", updated_at: "" },
      ],
      activeSessionId: "stale",
    });

    render(<SidebarPanel mode="sessions" {...defaultProps} sessions={[]} activeSessionId={null} />);

    expect(screen.queryByText("Stale Session")).toBeNull();
  });

  it("creates a blank scaffolded session from the New menu", async () => {
    const onCreateBlank = vi.fn().mockResolvedValue(undefined);
    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onCreateBlank={onCreateBlank}
      />,
    );
    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Blank PTS Script"));
    await waitFor(() => {
      expect(onCreateBlank).toHaveBeenCalledWith();
    });
  });

  it("dispatches switch-sidebar event when Browse Library is clicked", () => {
    const events: CustomEvent[] = [];
    const handler = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:switch-sidebar", handler);
    render(<SidebarPanel mode="sessions" {...defaultProps} />);
    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Browse Library"));
    expect(events.length).toBe(1);
    expect(events[0].detail).toEqual({ mode: "library" });
    window.removeEventListener("photondesk:switch-sidebar", handler);
  });

  it("disables duplicate current when there is no active session", () => {
    render(<SidebarPanel mode="sessions" {...defaultProps} />);
    fireEvent.click(screen.getByText("+ New"));
    expect(screen.getByText("Duplicate Current").getAttribute("disabled")).not.toBeNull();
  });

  it("duplicates the current session when one is active", async () => {
    const onDuplicateCurrent = vi.fn().mockResolvedValue(undefined);

    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onDuplicateCurrent={onDuplicateCurrent}
        sessions={[
          { id: "s1", name: "Current Work", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
        activeSessionId="s1"
      />,
    );
    fireEvent.click(screen.getByText("+ New"));
    fireEvent.click(screen.getByText("Duplicate Current"));
    await waitFor(() => {
      expect(onDuplicateCurrent).toHaveBeenCalledTimes(1);
    });
  });

  it("routes the Current Work Run action through the run callback", () => {
    const onRunCurrent = vi.fn();

    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onRunCurrent={onRunCurrent}
        activeSessionId="s1"
        currentDataSource="demo_etf"
        sessions={[
          { id: "s1", name: "Current Work", workspace_id: 0, run_count: 1, last_sharpe: 1.1, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );

    fireEvent.click(screen.getByRole("button", { name: "Run" }));

    expect(onRunCurrent).toHaveBeenCalledTimes(1);
  });

  it("does not open a session row while select mode is active", () => {
    const onOpen = vi.fn();

    render(
      <SidebarPanel
        mode="sessions"
        {...defaultProps}
        onOpenSession={onOpen}
        sessions={[
          { id: "s1", name: "Selectable", workspace_id: 0, run_count: 0, last_sharpe: null, created_at: "", updated_at: "", notes: "", tags: [], favorite: false },
        ]}
      />,
    );

    fireEvent.click(screen.getByText("Select"));
    fireEvent.click(screen.getByText("Selectable"));

    expect(onOpen).not.toHaveBeenCalled();
    expect(screen.getByText("1 of 1")).toBeTruthy();
  });

  it("shows data panel in data mode", () => {
    render(<SidebarPanel mode="data" {...defaultProps} />);
    expect(screen.getByText("Data")).toBeTruthy();
    expect(screen.getByText("Explorer")).toBeTruthy();
  });

  it("shows settings panel in settings mode", () => {
    render(<SidebarPanel mode="settings" {...defaultProps} />);
    expect(screen.getAllByText(/settings/i).length).toBeGreaterThan(0);
  });

  it("shows dataset filter input in data mode", () => {
    render(<SidebarPanel mode="data" {...defaultProps} />);
    expect(screen.getByPlaceholderText("Filter datasets...")).toBeTruthy();
  });

  it("shows rescan button in data mode", () => {
    render(<SidebarPanel mode="data" {...defaultProps} />);
    expect(screen.getByTitle("Rescan datasets")).toBeTruthy();
  });

  it("dispatches set-data-source with a resolvable PATH (not the bare filename) on double-click", async () => {
    mockBrowseCatalog.mockResolvedValueOnce({
      ...EMPTY_PAGE,
      total: 1,
      files: [
        {
          path: "/abs/data/spy_daily.csv",
          name: "spy_daily.csv",
          format: "csv",
          size_mb: 5.2,
          modified: null,
          rows: 1000,
          columns: [],
          symbols: [],
          date_range: null,
        },
      ],
    });

    const events: CustomEvent[] = [];
    const handler = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:set-data-source", handler);

    render(<SidebarPanel mode="data" {...defaultProps} />);

    const item = await screen.findByText("spy_daily.csv");
    fireEvent.dblClick(item);

    expect(events.length).toBe(1);
    // The downstream run/data routes need a resolvable path, not "spy_daily.csv".
    expect(events[0].detail).toEqual({ dataSource: "/abs/data/spy_daily.csv" });
    expect(events[0].detail.dataSource).not.toBe("spy_daily.csv");

    window.removeEventListener("photondesk:set-data-source", handler);
  });

  // B9: the sidebar lists one folder at a time and searches on the server.
  it("lists folders, opens one on click, and searches on the server", async () => {
    mockBrowseCatalog.mockResolvedValue({
      ...EMPTY_PAGE,
      dirs: [{ path: "/abs/data/bars", name: "bars" }],
    });
    render(<SidebarPanel mode="data" {...defaultProps} />);
    fireEvent.click(await screen.findByText("bars"));
    await waitFor(() =>
      expect(mockBrowseCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ dir: "/abs/data/bars", limit: 100 }),
      ),
    );
    fireEvent.change(screen.getByPlaceholderText("Filter datasets..."), {
      target: { value: "spy" },
    });
    await waitFor(() =>
      expect(mockBrowseCatalog).toHaveBeenCalledWith(
        expect.objectContaining({ dir: "/abs/data/bars", query: "spy" }),
      ),
    );
  });
});
