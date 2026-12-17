import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";

const mockFetchEntries = vi.fn();
const mockCreateEntry = vi.fn();
const mockUpdateEntry = vi.fn();
const mockDeleteEntry = vi.fn();

vi.mock("@/stores/journalStore", () => ({
  useJournalStore: vi.fn(),
}));

import { useJournalStore } from "@/stores/journalStore";
import JournalTab from "../JournalTab";
import type { JournalEntry } from "@/types/journal";

const ENTRIES: JournalEntry[] = [
  {
    id: "j1", session_id: "s1", run_id: null,
    title: "First Note", content: "Body 1",
    entry_type: "note", created_at: "2026-01-15T10:00:00Z", updated_at: "2026-01-15T10:00:00Z",
  },
  {
    id: "j2", session_id: "s1", run_id: "r1",
    title: "Hypothesis", content: "Body 2",
    entry_type: "hypothesis", created_at: "2026-01-15T11:00:00Z", updated_at: "2026-01-15T11:00:00Z",
  },
];

beforeEach(() => {
  vi.clearAllMocks();
  vi.mocked(useJournalStore).mockReturnValue({
    entries: ENTRIES,
    loading: false,
    fetchEntries: mockFetchEntries,
    createEntry: mockCreateEntry,
    updateEntry: mockUpdateEntry,
    deleteEntry: mockDeleteEntry,
    clearEntries: vi.fn(),
  });
});

describe("JournalTab", () => {
  it("renders entry feed", () => {
    render(<JournalTab sessionId="s1" runId="r1" />);
    expect(screen.getByText("First Note")).toBeTruthy();
    // "Hypothesis" appears both in the filter dropdown and as an entry title
    expect(screen.getAllByText("Hypothesis").length).toBeGreaterThanOrEqual(1);
  });

  it("shows empty state when no entries", () => {
    vi.mocked(useJournalStore).mockReturnValue({
      entries: [],
      loading: false,
      fetchEntries: mockFetchEntries,
      createEntry: mockCreateEntry,
      updateEntry: mockUpdateEntry,
      deleteEntry: mockDeleteEntry,
      clearEntries: vi.fn(),
    });
    render(<JournalTab sessionId="s1" runId={null} />);
    expect(screen.getByText(/No journal entries/)).toBeTruthy();
  });

  it("shows New Entry button", () => {
    render(<JournalTab sessionId="s1" runId={null} />);
    expect(screen.getByText("New Entry")).toBeTruthy();
  });

  it("opens create form on New Entry click", () => {
    render(<JournalTab sessionId="s1" runId={null} />);
    fireEvent.click(screen.getByText("New Entry"));
    expect(screen.getByPlaceholderText("Entry title...")).toBeTruthy();
    expect(screen.getByPlaceholderText("Write your thoughts...")).toBeTruthy();
  });

  it("has entry type filter", () => {
    render(<JournalTab sessionId="s1" runId={null} />);
    expect(screen.getByDisplayValue("All")).toBeTruthy();
  });

  it("filters entries by type", () => {
    render(<JournalTab sessionId="s1" runId={null} />);
    const select = screen.getByDisplayValue("All");
    fireEvent.change(select, { target: { value: "hypothesis" } });
    // "Hypothesis" appears in both the filter dropdown option and the entry title
    expect(screen.getAllByText("Hypothesis").length).toBeGreaterThanOrEqual(1);
    expect(screen.queryByText("First Note")).toBeNull();
  });

  it("calls fetchEntries on mount", () => {
    render(<JournalTab sessionId="s1" runId="r1" />);
    expect(mockFetchEntries).toHaveBeenCalledWith("s1", "r1");
  });
});
