import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, waitFor, fireEvent } from "@testing-library/react";
import ExpressionReference from "../ExpressionReference";

vi.mock("@/api/expressions", () => ({
  getExpressionReference: vi.fn(),
}));

import * as exprApi from "@/api/expressions";
const mockedApi = vi.mocked(exprApi);

const SAMPLE_REF = {
  variables: [
    { name: "C", description: "Close price", category: "price" },
    { name: "bars_held", description: "Bars since entry", category: "position" },
  ],
  functions: [
    { name: "MA", args: "(period)", description: "Moving Average" },
  ],
  indicators: [
    { pattern: "ma_N", example: "ma_20", description: "Moving Average (period N)" },
  ],
  operators: [">", "<", "&"],
};

describe("ExpressionReference", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("is collapsed by default", () => {
    render(<ExpressionReference visible={false} />);
    expect(screen.queryByText("Variables")).toBeNull();
  });

  it("fetches and renders reference when visible", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} />);
    await waitFor(() => {
      expect(screen.getByText("Variables")).toBeTruthy();
      expect(screen.getByText("Functions")).toBeTruthy();
      expect(screen.getByText("Indicators")).toBeTruthy();
    });
  });

  it("renders variable names", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} />);
    await waitFor(() => {
      expect(screen.getByText("C")).toBeTruthy();
      expect(screen.getByText("bars_held")).toBeTruthy();
    });
  });

  it("renders function names with args", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} />);
    await waitFor(() => {
      expect(screen.getByText("MA")).toBeTruthy();
      expect(screen.getByText("(period)")).toBeTruthy();
    });
  });

  it("renders indicator patterns", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} />);
    await waitFor(() => {
      expect(screen.getByText("ma_N")).toBeTruthy();
      expect(screen.getByText("ma_20")).toBeTruthy();
    });
  });

  it("caches data on subsequent renders", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    const { rerender } = render(<ExpressionReference visible={true} />);
    await waitFor(() => screen.getByText("Variables"));
    rerender(<ExpressionReference visible={false} />);
    rerender(<ExpressionReference visible={true} />);
    expect(mockedApi.getExpressionReference).toHaveBeenCalledTimes(1);
  });

  it("renders a Common patterns section with ready-made snippets", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={vi.fn()} />);
    await waitFor(() => {
      expect(screen.getByText("Common patterns")).toBeTruthy();
      expect(screen.getByText("Cross(C, MA(50))")).toBeTruthy();
    });
  });

  it("calls onInsert with the variable token when a variable chip is clicked", async () => {
    const onInsert = vi.fn();
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={onInsert} />);
    await waitFor(() => screen.getByText("C"));
    fireEvent.click(screen.getByText("C"));
    expect(onInsert).toHaveBeenCalledWith("C");
  });

  it("inserts a function with a call template when its row is clicked", async () => {
    const onInsert = vi.fn();
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={onInsert} />);
    await waitFor(() => screen.getByText("MA"));
    fireEvent.click(screen.getByText("MA"));
    expect(onInsert).toHaveBeenCalledWith("MA()");
  });

  it("inserts the indicator example when an indicator row is clicked", async () => {
    const onInsert = vi.fn();
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={onInsert} />);
    await waitFor(() => screen.getByText("ma_20"));
    fireEvent.click(screen.getByText("ma_20"));
    expect(onInsert).toHaveBeenCalledWith("ma_20");
  });

  it("inserts a common-pattern snippet when clicked", async () => {
    const onInsert = vi.fn();
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={onInsert} />);
    await waitFor(() => screen.getByText("Cross(C, MA(50))"));
    fireEvent.click(screen.getByText("Cross(C, MA(50))"));
    expect(onInsert).toHaveBeenCalledWith("Cross(C, MA(50))");
  });

  it("nudges the user when insert reports no focused editor", async () => {
    const onInsert = vi.fn().mockReturnValue(false);
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} onInsert={onInsert} />);
    await waitFor(() => screen.getByText("C"));
    fireEvent.click(screen.getByText("C"));
    await waitFor(() =>
      expect(screen.getByText(/Click into an expression or source editor first/)).toBeTruthy(),
    );
  });

  it("keeps tokens read-only (non-button) when onInsert is not provided", async () => {
    mockedApi.getExpressionReference.mockResolvedValue(SAMPLE_REF);
    render(<ExpressionReference visible={true} />);
    await waitFor(() => screen.getByText("C"));
    // no Common patterns section without insert capability
    expect(screen.queryByText("Common patterns")).toBeNull();
    // tokens are not clickable buttons
    expect(screen.getByText("C").closest("button")).toBeNull();
  });
});
