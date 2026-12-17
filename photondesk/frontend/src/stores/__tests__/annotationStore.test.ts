import { describe, it, expect, beforeEach, vi } from "vitest";
import { useAnnotationStore } from "../annotationStore";

vi.mock("@/api/annotations", () => ({
  listAnnotations: vi.fn(),
  upsertAnnotation: vi.fn(),
  deleteAnnotation: vi.fn(),
}));

import * as api from "@/api/annotations";

const mockList = vi.mocked(api.listAnnotations);
const mockUpsert = vi.mocked(api.upsertAnnotation);
const mockDelete = vi.mocked(api.deleteAnnotation);

beforeEach(() => {
  useAnnotationStore.setState({
    annotations: new Map(),
    loading: false,
  });
  vi.clearAllMocks();
});

describe("useAnnotationStore", () => {
  it("initializes with empty state", () => {
    const state = useAnnotationStore.getState();
    expect(state.annotations.size).toBe(0);
    expect(state.loading).toBe(false);
  });

  it("fetchAnnotations populates map keyed by trade_index", async () => {
    mockList.mockResolvedValue([
      { id: "a1", run_id: "r1", trade_index: 0, content: "note", tags: [], created_at: "", updated_at: "" },
      { id: "a2", run_id: "r1", trade_index: 3, content: "other", tags: ["tag"], created_at: "", updated_at: "" },
    ]);
    await useAnnotationStore.getState().fetchAnnotations("s1", "r1");
    const { annotations } = useAnnotationStore.getState();
    expect(annotations.size).toBe(2);
    expect(annotations.get(0)?.content).toBe("note");
    expect(annotations.get(3)?.content).toBe("other");
  });

  it("saveAnnotation calls upsert and updates store", async () => {
    const saved = { id: "a1", run_id: "r1", trade_index: 0, content: "saved", tags: [], created_at: "", updated_at: "" };
    mockUpsert.mockResolvedValue(saved);
    await useAnnotationStore.getState().saveAnnotation("s1", "r1", 0, { content: "saved", tags: [] });
    expect(mockUpsert).toHaveBeenCalledWith("s1", "r1", 0, { content: "saved", tags: [] });
    expect(useAnnotationStore.getState().annotations.get(0)?.content).toBe("saved");
  });

  it("deleteAnnotation removes from store", async () => {
    useAnnotationStore.setState({
      annotations: new Map([[0, { id: "a1", run_id: "r1", trade_index: 0, content: "x", tags: [], created_at: "", updated_at: "" }]]),
    });
    mockDelete.mockResolvedValue(undefined);
    await useAnnotationStore.getState().deleteAnnotation("s1", "r1", 0);
    expect(useAnnotationStore.getState().annotations.size).toBe(0);
  });

  it("clearAnnotations resets state", () => {
    useAnnotationStore.setState({
      annotations: new Map([[0, { id: "a1", run_id: "r1", trade_index: 0, content: "x", tags: [], created_at: "", updated_at: "" }]]),
    });
    useAnnotationStore.getState().clearAnnotations();
    expect(useAnnotationStore.getState().annotations.size).toBe(0);
  });
});
