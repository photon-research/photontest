import { describe, it, expect, vi, beforeEach } from "vitest";

const apiGet = vi.fn();
vi.mock("../client", () => ({ apiGet: (...args: unknown[]) => apiGet(...args) }));

describe("loadEngineOptionsSchema", () => {
  beforeEach(() => {
    vi.resetModules();
    apiGet.mockReset();
  });

  it("fetches once and caches the options", async () => {
    apiGet.mockResolvedValue({ options: [{ key: "engine" }] });
    const { loadEngineOptionsSchema } = await import("../engineOptions");
    expect(await loadEngineOptionsSchema()).toEqual([{ key: "engine" }]);
    await loadEngineOptionsSchema();
    expect(apiGet).toHaveBeenCalledTimes(1);
    expect(apiGet).toHaveBeenCalledWith("/engine-options/schema");
  });

  it("retries after a failed load", async () => {
    apiGet.mockRejectedValueOnce(new Error("down")).mockResolvedValue({ options: [] });
    const { loadEngineOptionsSchema } = await import("../engineOptions");
    await expect(loadEngineOptionsSchema()).rejects.toThrow("down");
    expect(await loadEngineOptionsSchema()).toEqual([]);
    expect(apiGet).toHaveBeenCalledTimes(2);
  });
});
