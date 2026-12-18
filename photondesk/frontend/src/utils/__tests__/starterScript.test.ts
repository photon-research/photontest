import { beforeEach, describe, expect, it, vi } from "vitest";

const loaded = (runOnOpen: boolean) => ({
  source_text: "Settings:\n",
  source_format: "rts",
  metadata: { title: "Classic ETF Portfolio" },
  origin_path: "/home/me/PhotonTest/scripts/classic_etf_portfolio.rts",
  origin_file: null,
  run_on_open: runOnOpen,
});
vi.mock("@/api/library", () => ({ starterScript: vi.fn() }));

const createSession = vi.fn(async () => ({ id: "s-1", name: "Classic ETF Portfolio" }));
vi.mock("@/stores/sessionStore", () => ({
  useSessionStore: { getState: () => ({ createSession }) },
}));

import { starterScript } from "@/api/library";
import { createStarterScriptSession, takeRunOnOpen } from "@/utils/starterScript";

describe("first-run starter script", () => {
  beforeEach(() => createSession.mockClear());

  it("runs once when its tab opens, so a new install opens on results", async () => {
    vi.mocked(starterScript).mockResolvedValue(loaded(true) as never);
    const session = await createStarterScriptSession(0);
    expect(createSession).toHaveBeenCalledWith(expect.objectContaining({ source_format: "rts", workspace_id: 0 }));
    expect(takeRunOnOpen(session.id)).toBe(true);
    expect(takeRunOnOpen(session.id)).toBe(false);
    expect(takeRunOnOpen("another-session")).toBe(false);
  });

  it("never runs a starter the user edited", async () => {
    vi.mocked(starterScript).mockResolvedValue(loaded(false) as never);
    const session = await createStarterScriptSession(0);
    expect(takeRunOnOpen(session.id)).toBe(false);
  });
});
