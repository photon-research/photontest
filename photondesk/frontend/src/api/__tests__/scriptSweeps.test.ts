import { beforeEach, describe, expect, it, vi } from "vitest";
import { startAloneRuns, startScriptSweep } from "../scriptSweeps";

const fetchMock = vi.fn();
globalThis.fetch = fetchMock;

beforeEach(() => fetchMock.mockReset().mockResolvedValue({ ok: true, json: () => Promise.resolve({ id: "sw1" }) }));

describe("RTS script job engine options", () => {
  it("includes engine options in script sweep requests", async () => {
    await startScriptSweep("s1", { mode: "random", engine_options: { core: "rust" } });
    expect(JSON.parse((fetchMock.mock.calls[0][1] as RequestInit).body as string)).toEqual({ mode: "random", engine_options: { core: "rust" } });
  });

  it("includes engine options in Alone requests", async () => {
    await startAloneRuns("s1", "r1", { core: "rust" });
    expect(JSON.parse((fetchMock.mock.calls[0][1] as RequestInit).body as string)).toEqual({ portfolio_run_id: "r1", engine_options: { core: "rust" } });
  });
});
