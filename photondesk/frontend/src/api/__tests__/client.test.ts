import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { apiGet, apiPost, checkHealth, ApiError } from "../client";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

describe("API client", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("apiGet fetches from /api/ prefix", async () => {
    const mockResponse = { status: "ok" };
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(mockResponse), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    const result = await apiGet<{ status: string }>("/health");
    expect(fetch).toHaveBeenCalledWith("/api/health", expect.any(Object));
    expect(result).toEqual(mockResponse);
  });

  it("checkHealth returns health response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify({ status: "ok", version: "0.1.0" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    const health = await checkHealth();
    expect(health.status).toBe("ok");
    expect(health.version).toBe("0.1.0");
  });

  it("apiGet throws on non-ok response", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Not Found", { status: 404 })
    );

    await expect(apiGet("/missing")).rejects.toThrow("404");
  });
});

describe("API client — timeout / abort / retry (L5)", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("passes an AbortSignal to fetch and aborts after the timeout", async () => {
    let capturedSignal: AbortSignal | undefined;
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
      capturedSignal = (init as RequestInit).signal ?? undefined;
      // Never resolves on its own — only the timeout abort should settle it.
      return new Promise<Response>((_resolve, reject) => {
        capturedSignal?.addEventListener("abort", () =>
          reject(new DOMException("Aborted", "AbortError")),
        );
      });
    });

    const promise = apiGet("/slow", { timeoutMs: 1000, retries: 0 });
    const assertion = expect(promise).rejects.toThrow(/timed out|timeout/i);
    expect(capturedSignal).toBeInstanceOf(AbortSignal);
    await vi.advanceTimersByTimeAsync(1000);
    await assertion;
  });

  it("aborts when the caller's signal fires", async () => {
    const controller = new AbortController();
    vi.spyOn(globalThis, "fetch").mockImplementation((_url, init) => {
      const signal = (init as RequestInit).signal;
      return new Promise<Response>((_resolve, reject) => {
        signal?.addEventListener("abort", () =>
          reject(new DOMException("Aborted", "AbortError")),
        );
      });
    });

    const promise = apiGet("/slow", { signal: controller.signal, retries: 0 });
    const assertion = expect(promise).rejects.toThrow();
    controller.abort();
    await assertion;
  });

  it("retries a GET on a 503 then succeeds", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response("nope", { status: 503 }))
      .mockResolvedValueOnce(jsonResponse({ ok: true }));

    const promise = apiGet<{ ok: boolean }>("/flaky", { retries: 1 });
    await vi.runAllTimersAsync();
    await expect(promise).resolves.toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("retries a GET on a network error then succeeds", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce(jsonResponse({ ok: true }));

    const promise = apiGet<{ ok: boolean }>("/flaky-net", { retries: 1 });
    await vi.runAllTimersAsync();
    await expect(promise).resolves.toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("does NOT retry a 4xx client error", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("bad", { status: 400 }));

    const promise = apiGet("/bad", { retries: 3 });
    const assertion = expect(promise).rejects.toBeInstanceOf(ApiError);
    await vi.runAllTimersAsync();
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("does NOT retry POST by default (non-idempotent)", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("err", { status: 503 }));

    const promise = apiPost("/sessions/x/run");
    const assertion = expect(promise).rejects.toBeInstanceOf(ApiError);
    await vi.runAllTimersAsync();
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("gives up after exhausting retries", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValue(new Response("err", { status: 503 }));

    const promise = apiGet("/down", { retries: 2 });
    const assertion = expect(promise).rejects.toBeInstanceOf(ApiError);
    await vi.runAllTimersAsync();
    await assertion;
    expect(fetchMock).toHaveBeenCalledTimes(3); // initial + 2 retries
  });
});
