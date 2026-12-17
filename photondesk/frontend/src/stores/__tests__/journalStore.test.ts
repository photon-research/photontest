import { describe, it, expect, beforeEach, vi } from "vitest";
import { useJournalStore } from "../journalStore";

vi.mock("@/api/journal", () => ({
  listJournalEntries: vi.fn(),
  createJournalEntry: vi.fn(),
  updateJournalEntry: vi.fn(),
  deleteJournalEntry: vi.fn(),
}));

import * as api from "@/api/journal";

const mockList = vi.mocked(api.listJournalEntries);
const mockCreate = vi.mocked(api.createJournalEntry);
const mockUpdate = vi.mocked(api.updateJournalEntry);
const mockDelete = vi.mocked(api.deleteJournalEntry);

const ENTRY = {
  id: "j1",
  session_id: "s1",
  run_id: null,
  title: "Note",
  content: "Body",
  entry_type: "note" as const,
  created_at: "2026-01-01",
  updated_at: "2026-01-01",
};

beforeEach(() => {
  useJournalStore.setState({ entries: [], loading: false });
  vi.clearAllMocks();
});

describe("useJournalStore", () => {
  it("initializes with empty state", () => {
    const state = useJournalStore.getState();
    expect(state.entries).toEqual([]);
    expect(state.loading).toBe(false);
  });

  it("fetchEntries populates list", async () => {
    mockList.mockResolvedValue([ENTRY]);
    await useJournalStore.getState().fetchEntries("s1");
    expect(useJournalStore.getState().entries).toHaveLength(1);
    expect(useJournalStore.getState().entries[0].title).toBe("Note");
  });

  it("fetchEntries with runId passes it to API", async () => {
    mockList.mockResolvedValue([]);
    await useJournalStore.getState().fetchEntries("s1", "r1");
    expect(mockList).toHaveBeenCalledWith("s1", "r1");
  });

  it("createEntry adds to list", async () => {
    mockCreate.mockResolvedValue(ENTRY);
    await useJournalStore.getState().createEntry("s1", { title: "Note", content: "Body" });
    expect(useJournalStore.getState().entries).toHaveLength(1);
  });

  it("updateEntry replaces entry in list", async () => {
    useJournalStore.setState({ entries: [ENTRY] });
    const updated = { ...ENTRY, title: "Updated" };
    mockUpdate.mockResolvedValue(updated);
    await useJournalStore.getState().updateEntry("s1", "j1", { title: "Updated" });
    expect(useJournalStore.getState().entries[0].title).toBe("Updated");
  });

  it("deleteEntry removes from list", async () => {
    useJournalStore.setState({ entries: [ENTRY] });
    mockDelete.mockResolvedValue(undefined);
    await useJournalStore.getState().deleteEntry("s1", "j1");
    expect(useJournalStore.getState().entries).toHaveLength(0);
  });

  it("clearEntries resets state", () => {
    useJournalStore.setState({ entries: [ENTRY] });
    useJournalStore.getState().clearEntries();
    expect(useJournalStore.getState().entries).toEqual([]);
  });
});
