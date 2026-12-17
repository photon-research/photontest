import { render, screen, waitFor, fireEvent, within } from "@testing-library/react";
import { describe, it, expect, vi, beforeEach } from "vitest";
import LibraryPanel from "../LibraryPanel";
import { listRoots, browseRoot, loadFile, sessionForFile } from "@/api/library";
import { useWorkspaceStore } from "@/stores/workspaceStore";

vi.mock("@/api/library", () => ({
  listRoots: vi.fn().mockResolvedValue([
    { id: "builtin", label: "Built-in Examples", path: "/examples", builtin: true, accessible: true },
  ]),
  browseRoot: vi.fn().mockResolvedValue({
    name: "", path: "", type: "dir",
    children: [
      { name: "hello.py", path: "hello.py", type: "file", file_format: "py", title: "Hello Strategy", description: "Test", strategy_count: 1 },
    ],
  }),
  loadFile: vi.fn().mockResolvedValue({
    portfolio_config: { name: "Hello", strategies: [], initial_capital: 100000, data_source: "", start_date: "2020-01-01", end_date: "2024-01-01", benchmark_source: null, engine_options: {} },
    source_text: "Portfolio: Hello",
    source_format: "pts",
    metadata: { title: "Hello Strategy", description: "Test", strategy_count: 1, file_path: "hello.py" },
  }),
  addRoot: vi.fn(),
  sessionForFile: vi.fn().mockResolvedValue(null),
}));

const mockCreateSession = vi.fn().mockResolvedValue({ id: "new-session", name: "Hello Strategy" });
vi.mock("@/stores/sessionStore", () => ({
  useSessionStore: { getState: () => ({ createSession: mockCreateSession, sessions: [{ id: "kept" }], fetchSessions: vi.fn() }) },
}));

describe("LibraryPanel", () => {
  const onOpenSession = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("loads and displays built-in root", async () => {
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => {
      expect(screen.getByText("Hello Strategy")).toBeTruthy();
    });
  });

  it("shows preview on file click", async () => {
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => screen.getByText("Hello Strategy"));
    fireEvent.click(screen.getByText("Hello Strategy"));
    await waitFor(() => {
      expect(screen.getByText("Open as Session")).toBeTruthy();
    });
  });

  it("creates session on Open as Session click", async () => {
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => screen.getByText("Hello Strategy"));
    fireEvent.click(screen.getByText("Hello Strategy"));
    await waitFor(() => screen.getByText("Open as Session"));
    fireEvent.click(screen.getByText("Open as Session"));
    await waitFor(() => {
      expect(mockCreateSession).toHaveBeenCalled();
      expect(onOpenSession).toHaveBeenCalledWith("new-session", "Hello Strategy");
    });
  });

  it("shows a skeleton list while browsing a root", async () => {
    // Make browseRoot hang so the loading state is observable.
    vi.mocked(browseRoot).mockImplementationOnce(() => new Promise(() => {}));
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => {
      const status = screen.getByRole("status", { name: "Loading" });
      expect(status.querySelectorAll(".animate-pulse").length).toBeGreaterThan(0);
    });
  });

  it("shows an empty state when a root has no strategy files", async () => {
    vi.mocked(browseRoot).mockResolvedValueOnce({
      name: "", path: "", type: "dir", children: [],
    });
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => {
      expect(screen.getByTestId("empty-state")).toBeTruthy();
      expect(screen.getByText(/no strategies/i)).toBeTruthy();
    });
  });

  it("shows an empty state with an add-directory CTA when there are no roots", async () => {
    vi.mocked(listRoots).mockResolvedValueOnce([]);
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => {
      const empty = screen.getByTestId("empty-state");
      expect(empty).toBeTruthy();
      expect(within(empty).getByRole("button", { name: /add directory/i })).toBeTruthy();
    });
  });

  it("keeps the folder just picked when an earlier folder load answers late", async () => {
    vi.mocked(listRoots).mockResolvedValueOnce([
      { id: "slow", label: "Slow", path: "/slow", builtin: false, accessible: true },
      { id: "fast", label: "Fast", path: "/fast", builtin: false, accessible: true },
    ]);
    let finishSlow: (tree: Awaited<ReturnType<typeof browseRoot>>) => void = () => {};
    vi.mocked(browseRoot).mockImplementation((rootId: string) => rootId === "slow"
      ? new Promise((resolve) => { finishSlow = resolve; })
      : Promise.resolve({ name: "", path: "", type: "dir", children: [
        { name: "fast.rts", path: "fast.rts", type: "file", file_format: "rts", title: "Fast Strategy", description: "", strategy_count: 1 },
      ] }));
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    const picker = await screen.findByRole("combobox");
    fireEvent.change(picker, { target: { value: "fast" } });
    await screen.findByText("Fast Strategy");
    finishSlow({ name: "", path: "", type: "dir", children: [
      { name: "slow.rts", path: "slow.rts", type: "file", file_format: "rts", title: "Slow Strategy", description: "", strategy_count: 1 },
    ] });
    await new Promise((r) => setTimeout(r, 0));
    expect(screen.getByText("Fast Strategy")).toBeTruthy();
    expect(screen.queryByText("Slow Strategy")).toBeNull();
  });

  const RTS_FILE = {
    portfolio_config: null, source_text: "Strategy: A\n", source_format: "rts" as const,
    origin_path: "/scripts/trend.rts", origin_file: null,
    metadata: { title: "trend", description: "", strategy_count: 1, file_path: "trend.rts" },
  };

  async function openFirstFile() {
    // An earlier test replaced the folder listing: list the one example file again.
    vi.mocked(browseRoot).mockResolvedValue({
      name: "", path: "", type: "dir",
      children: [{ name: "hello.py", path: "hello.py", type: "file", file_format: "py", title: "Hello Strategy", description: "Test", strategy_count: 1 }],
    });
    render(<LibraryPanel onOpenSession={onOpenSession} />);
    await waitFor(() => screen.getByText("Hello Strategy"));
    fireEvent.click(screen.getByText("Hello Strategy"));
    fireEvent.click(await screen.findByText("Open as Session"));
  }

  it("creates the session in the active workspace", async () => {
    useWorkspaceStore.setState({ activeIndex: 2 });
    await openFirstFile();
    await waitFor(() => expect(mockCreateSession).toHaveBeenCalled());
    expect(mockCreateSession.mock.calls[0][0].workspace_id).toBe(2);
    useWorkspaceStore.setState({ activeIndex: 0 });
  });

  it("reopens the session already made from an .rts file instead of a new one", async () => {
    vi.mocked(loadFile).mockResolvedValueOnce(RTS_FILE);
    vi.mocked(sessionForFile).mockResolvedValueOnce({ id: "kept", name: "trend", workspace_id: 0 });
    await openFirstFile();
    await waitFor(() => expect(onOpenSession).toHaveBeenCalledWith("kept", "trend"));
    expect(sessionForFile).toHaveBeenCalledWith("/scripts/trend.rts");
    expect(mockCreateSession).not.toHaveBeenCalled();
  });

  it("shows a script kept in another workspace there (switching to it)", async () => {
    vi.mocked(loadFile).mockResolvedValueOnce(RTS_FILE);
    vi.mocked(sessionForFile).mockResolvedValueOnce({ id: "kept", name: "trend", workspace_id: 3 });
    const shown = vi.fn();
    window.addEventListener("photondesk:show-session", shown);
    await openFirstFile();
    await waitFor(() => expect(shown).toHaveBeenCalledTimes(1));
    expect((shown.mock.calls[0][0] as CustomEvent).detail).toMatchObject({ session_id: "kept", workspace_id: 3 });
    expect(mockCreateSession).not.toHaveBeenCalled();
    window.removeEventListener("photondesk:show-session", shown);
  });

  it("shows a failed open inline", async () => {
    vi.mocked(loadFile).mockRejectedValueOnce(new Error('422: {"detail":"Path is outside root directory"}'));
    await openFirstFile();
    expect((await screen.findByRole("alert")).textContent).toContain("Could not open hello.py: Path is outside root directory");
  });
});
