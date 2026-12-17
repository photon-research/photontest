import { describe, expect, it } from "vitest";
import { createWorkingSessionDraft } from "../sessionSeeds";

describe("sessionSeeds", () => {
  it("creates a saved working draft for manual session creation", () => {
    const draft = createWorkingSessionDraft(2);
    expect(draft.workspace_id).toBe(2);
    expect(draft.name).toBe("Blank PTS Script");
    expect(draft.notes).toContain("starter");
    expect(draft.start_date).toBe("2020-01-01");
    expect(draft.end_date).toBe("2024-01-01");
    expect(draft.data_source).toBe("demo_etf");
    expect(draft.portfolio_config?.strategies).toHaveLength(1);
  });
});
