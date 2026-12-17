import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import TradeAnnotationPopover from "../TradeAnnotationPopover";

const mockSaveAnnotation = vi.fn();
const mockDeleteAnnotation = vi.fn();

vi.mock("@/stores/annotationStore", () => ({
  useAnnotationStore: () => ({
    saveAnnotation: mockSaveAnnotation,
    deleteAnnotation: mockDeleteAnnotation,
  }),
}));

describe("TradeAnnotationPopover", () => {
  const baseProps = {
    sessionId: "s1",
    runId: "r1",
    tradeIndex: 0,
    onClose: vi.fn(),
  };

  it("renders empty form for new annotation", () => {
    render(<TradeAnnotationPopover {...baseProps} annotation={null} />);
    expect(screen.getByPlaceholderText("Add annotation...")).toBeTruthy();
    expect(screen.getByText("Save")).toBeTruthy();
    expect(screen.getByText("Cancel")).toBeTruthy();
  });

  it("renders existing annotation content", () => {
    const annotation = {
      id: "a1", run_id: "r1", trade_index: 0,
      content: "Existing note", tags: ["momentum"],
      created_at: "", updated_at: "",
    };
    render(<TradeAnnotationPopover {...baseProps} annotation={annotation} />);
    const textarea = screen.getByPlaceholderText("Add annotation...") as HTMLTextAreaElement;
    expect(textarea.value).toBe("Existing note");
  });

  it("calls saveAnnotation on Save click", async () => {
    mockSaveAnnotation.mockResolvedValue(undefined);
    render(<TradeAnnotationPopover {...baseProps} annotation={null} />);
    const textarea = screen.getByPlaceholderText("Add annotation...");
    fireEvent.change(textarea, { target: { value: "New note" } });
    fireEvent.click(screen.getByText("Save"));
    expect(mockSaveAnnotation).toHaveBeenCalledWith("s1", "r1", 0, { content: "New note", tags: [] });
  });

  it("calls onClose on Cancel click", () => {
    render(<TradeAnnotationPopover {...baseProps} annotation={null} />);
    fireEvent.click(screen.getByText("Cancel"));
    expect(baseProps.onClose).toHaveBeenCalled();
  });

  it("shows Delete button for existing annotation", () => {
    const annotation = {
      id: "a1", run_id: "r1", trade_index: 0,
      content: "note", tags: [], created_at: "", updated_at: "",
    };
    render(<TradeAnnotationPopover {...baseProps} annotation={annotation} />);
    expect(screen.getByText("Delete")).toBeTruthy();
  });

  it("does not show Delete button for new annotation", () => {
    render(<TradeAnnotationPopover {...baseProps} annotation={null} />);
    expect(screen.queryByText("Delete")).toBeNull();
  });

  it("calls onClose on Escape key", () => {
    render(<TradeAnnotationPopover {...baseProps} annotation={null} />);
    fireEvent.keyDown(screen.getByPlaceholderText("Add annotation..."), { key: "Escape" });
    expect(baseProps.onClose).toHaveBeenCalled();
  });
});
