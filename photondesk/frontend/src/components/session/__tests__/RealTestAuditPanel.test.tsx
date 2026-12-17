import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const mockAuditRealTestScript = vi.fn();

vi.mock("@/api/realtest", () => ({
  auditRealTestScript: (...args: unknown[]) => mockAuditRealTestScript(...args),
}));

import RealTestAuditPanel from "../RealTestAuditPanel";

describe("RealTestAuditPanel", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockAuditRealTestScript.mockResolvedValue({
      source_path: "inline.rts",
      summary: {
        "first-class": 2,
        translated: 1,
        "recipe-required": 1,
        "live-rejected": 0,
        unsupported: 1,
      },
      findings: [
        {
          compatibility_class: "recipe-required",
          path: "Test.Pyramiding",
          construct: "Pyramiding",
          message: "Review add-to-position semantics.",
          evidence: "Pyramiding: 2",
          suggested_alternative: "Use blended-position behavior.",
        },
        {
          compatibility_class: "unsupported",
          path: "line 9",
          construct: "Orders",
          message: "RealTest Orders workflow is not imported as strategy code.",
          evidence: "Orders:",
        },
      ],
      import_notes: [],
    });
  });

  it("audits pasted RealTest source and renders compatibility blockers", async () => {
    render(<RealTestAuditPanel />);

    fireEvent.change(screen.getByLabelText("RealTest source"), {
      target: { value: "Strategy: Test\n    Pyramiding: 2\nOrders:\n" },
    });
    fireEvent.click(screen.getByRole("button", { name: "Audit" }));

    await waitFor(() => {
      expect(mockAuditRealTestScript).toHaveBeenCalledWith({
        script_text: "Strategy: Test\n    Pyramiding: 2\nOrders:\n",
        source_name: "inline.rts",
      });
    });
    expect(screen.getByText("unsupported: 1")).toBeTruthy();
    expect(screen.getByText("recipe-required: 1")).toBeTruthy();
    expect(screen.getByText("Pyramiding")).toBeTruthy();
    expect(screen.getByText("Orders")).toBeTruthy();
    expect(screen.getByText("Supported next step: Use blended-position behavior.")).toBeTruthy();
  });
});
