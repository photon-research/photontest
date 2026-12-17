import { describe, it, expect, vi, beforeEach } from "vitest";
import { auditRealTestScript } from "../realtest";

const mockFetch = vi.fn();
globalThis.fetch = mockFetch;

beforeEach(() => {
  mockFetch.mockReset();
});

describe("auditRealTestScript", () => {
  it("posts pasted RealTest source to the audit endpoint", async () => {
    mockFetch.mockResolvedValueOnce({
      ok: true,
      json: () =>
        Promise.resolve({
          source_path: "inline.rts",
          summary: {
            "first-class": 1,
            translated: 0,
            "recipe-required": 0,
            "live-rejected": 0,
            unsupported: 0,
          },
          findings: [],
          import_notes: [],
        }),
    });

    const report = await auditRealTestScript({
      script_text: "Strategy: Test\n",
      source_name: "inline.rts",
    });

    expect(mockFetch).toHaveBeenCalledWith(
      "/api/realtest/audit",
      expect.objectContaining({
        method: "POST",
        body: JSON.stringify({
          script_text: "Strategy: Test\n",
          source_name: "inline.rts",
        }),
      }),
    );
    expect(report.summary["first-class"]).toBe(1);
  });
});
