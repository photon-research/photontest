import { describe, it, expect, beforeEach, vi } from "vitest";
import { listSessions, createSession, getSession, updateSession, deleteSession, cloneSession, updateSessionSource } from "../sessions";
import type { Session } from "@/types/session";

const mockFetch = vi.fn();
globalThis.fetch = mockFetch;

function mockResponse(body: unknown, status = 200) {
  mockFetch.mockResolvedValueOnce({
    ok: status >= 200 && status < 300,
    status,
    json: () => Promise.resolve(body),
    text: () => Promise.resolve(JSON.stringify(body)),
  });
}

beforeEach(() => {
  mockFetch.mockReset();
});

describe("listSessions", () => {
  it("fetches session list", async () => {
    mockResponse([{ id: "abc", name: "Test" }]);
    const result = await listSessions();
    expect(result).toHaveLength(1);
    expect(mockFetch).toHaveBeenCalledWith("/api/sessions", expect.objectContaining({ method: "GET" }));
  });

  it("passes search params", async () => {
    mockResponse([]);
    await listSessions({ search: "rsi" });
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions?search=rsi",
      expect.anything(),
    );
  });
});

describe("createSession", () => {
  it("posts new session", async () => {
    mockResponse({ id: "new", name: "My Session" });
    const result = await createSession({ name: "My Session" });
    expect(result.name).toBe("My Session");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions",
      expect.objectContaining({ method: "POST" }),
    );
  });
});

describe("getSession", () => {
  it("fetches session by id", async () => {
    mockResponse({ id: "abc", name: "Detail" });
    const result = await getSession("abc");
    expect(result.id).toBe("abc");
  });
});

describe("a session opened again while its last edit is on its way", () => {
  it.each([false, true])("is read after that save (it failed: %s)", async (failed) => {
    let answer: () => void = () => {};
    mockFetch.mockImplementationOnce(() => new Promise((resolve, reject) => {
      answer = () => (failed ? reject(new TypeError("offline")) : resolve({ ok: true, status: 200, json: async () => ({}) }));
    }));
    const save = updateSessionSource("abc", { source_text: "x", source_format: "rts" }, { keepalive: true }).catch(() => {});
    mockResponse({ id: "abc" });
    const opened = getSession("abc");
    await new Promise((resolve) => setTimeout(resolve, 5));
    expect(mockFetch.mock.calls.map(([, init]) => [init.method, init.keepalive])).toEqual([["PUT", true]]);
    answer();
    await save;
    expect((await opened).id).toBe("abc");
    expect(mockFetch).toHaveBeenCalledTimes(2);
  });

  it("a script too large for a page that goes is sent as usual", async () => {
    mockResponse({});
    await updateSessionSource("abc", { source_text: "x".repeat(70_000), source_format: "rts" }, { keepalive: true });
    expect(mockFetch.mock.calls[0][1].keepalive).toBe(false);
  });
});

describe("updateSession", () => {
  it("updates session", async () => {
    mockResponse({ id: "abc", name: "Renamed" });
    const result = await updateSession("abc", { name: "Renamed" });
    expect(result.name).toBe("Renamed");
  });
});

describe("deleteSession", () => {
  it("deletes session", async () => {
    mockFetch.mockResolvedValueOnce({ ok: true, status: 204 });
    await deleteSession("abc");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/abc",
      expect.objectContaining({ method: "DELETE" }),
    );
  });
});

describe("cloneSession", () => {
  it("clones session", async () => {
    mockResponse({ id: "clone-id", name: "Original (copy)" });
    const result = await cloneSession("abc");
    expect(result.name).toBe("Original (copy)");
    expect(result.id).toBe("clone-id");
  });
});

describe("updateSessionSource", () => {
  it("sends source update request", async () => {
    mockResponse({ id: "s1", name: "DSL", source_sync_status: "synced" });
    const result = await updateSessionSource("s1", {
      source_text: "Portfolio: DSL\n",
      source_format: "pts",
    });
    expect(result.source_sync_status).toBe("synced");
    expect(mockFetch).toHaveBeenCalledWith(
      "/api/sessions/s1/source",
      expect.objectContaining({ method: "PUT" }),
    );
  });
});

describe("session source types", () => {
  it("allows source-aware session payloads", () => {
    const session: Session = {
      id: "s1",
      name: "DSL",
      workspace_id: 0,
      portfolio_config: null,
      data_source: null,
      start_date: null,
      end_date: null,
      engine_options: null,
      source_text: "Portfolio: DSL",
      source_format: "pts",
      source_sync_status: "synced",
      source_diagnostics: [],
      source_origin: "source",
      tags: [],
      favorite: false,
      created_at: "",
      updated_at: "",
      notes: "",
      run_count: 0,
    };
    expect(session.source_format).toBe("pts");
  });
});
