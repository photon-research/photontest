import { describe, it, expect, beforeEach, vi } from "vitest";
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";

const api = vi.hoisted(() => ({
  listComparisons: vi.fn(),
  createComparison: vi.fn(),
  updateComparison: vi.fn(),
  deleteComparison: vi.fn(),
}));
vi.mock("@/api/runHistory", () => api);

import SavedComparisons from "../SavedComparisons";
import { useSavedComparesStore } from "@/stores/savedComparesStore";
import type { SavedComparison } from "@/types/runHistory";

const saved = (id: string, name: string): SavedComparison => ({
  id,
  name,
  session_id: null,
  state: { runs: [{ sessionId: "s1", runId: "r1" }], baselineRunId: null, hidden: [], splitDate: null },
  created_at: "t",
  updated_at: "t",
});

beforeEach(() => {
  Object.values(api).forEach((fn) => fn.mockReset());
  api.listComparisons.mockResolvedValue([saved("c1", "Old name")]);
  useSavedComparesStore.setState({ sets: [], loaded: false });
});

describe("SavedComparisons rename", () => {
  it("renames a saved comparison inline with one request", async () => {
    api.updateComparison.mockImplementation(async (id: string, body: { name: string }) => ({ ...saved(id, body.name) }));
    render(<SavedComparisons scope="global" />);
    await screen.findByText("Old name");

    fireEvent.click(screen.getByRole("button", { name: "Rename saved comparison Old name" }));
    const input = screen.getByRole("textbox", { name: "New name for Old name" });
    fireEvent.change(input, { target: { value: "Best three" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    await waitFor(() => expect(screen.getByText("Best three")).toBeTruthy());
    expect(api.updateComparison).toHaveBeenCalledTimes(1);
    expect(api.updateComparison).toHaveBeenCalledWith("c1", { name: "Best three" });
  });

  it("Escape cancels and F2 on a row starts the rename", async () => {
    render(<SavedComparisons scope="global" />);
    const row = await screen.findByRole("button", { name: "Load saved comparison Old name" });
    fireEvent.keyDown(row, { key: "F2" });
    const input = screen.getByRole("textbox", { name: "New name for Old name" });
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("textbox", { name: "New name for Old name" })).toBeNull();
    expect(api.updateComparison).not.toHaveBeenCalled();
  });
});
