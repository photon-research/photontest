const API_BASE = "/api";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string
  ) {
    super(`${status}: ${message}`);
    this.name = "ApiError";
  }
}

/** Thrown when a request exceeds its timeout (distinct from a caller abort). */
export class TimeoutError extends Error {
  constructor(public timeoutMs: number) {
    super(`Request timed out after ${timeoutMs}ms`);
    this.name = "TimeoutError";
  }
}

/** Per-request robustness options (L5: timeout / abort / retry). */
export interface RequestOptions {
  /** Abort the request after this many ms. Default 30000. 0 disables the timeout. */
  timeoutMs?: number;
  /** Caller-supplied abort signal; composed with the timeout (either aborts). */
  signal?: AbortSignal;
  /**
   * Retries on TRANSIENT failures (network error / timeout / 5xx / 429) with
   * exponential backoff. Defaults: 2 for idempotent GET, 0 for mutations
   * (POST/PUT/DELETE) so a request is never re-sent and a run/sweep can't be
   * double-submitted. A caller abort never retries.
   */
  retries?: number;
  /** Base backoff in ms (doubled each attempt). Default 300. */
  retryBaseMs?: number;
}

const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_RETRY_BASE_MS = 300;
const MAX_RETRY_DELAY_MS = 5_000;

function defaultRetries(method: string): number {
  return method.toUpperCase() === "GET" ? 2 : 0;
}

/** Transient HTTP statuses worth retrying (server-side / overload). */
function isTransientStatus(status: number): boolean {
  return status === 429 || (status >= 500 && status <= 599);
}

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException("Aborted", "AbortError"));
    };
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function isAbort(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

/**
 * Run a single fetch attempt with a timeout, composing the caller's signal with
 * an internal timeout controller so either aborts the in-flight request.
 */
async function fetchOnce(
  url: string,
  init: RequestInit,
  timeoutMs: number,
  callerSignal?: AbortSignal,
): Promise<Response> {
  const controller = new AbortController();
  let timedOut = false;
  let timer: ReturnType<typeof setTimeout> | undefined;

  const onCallerAbort = () => controller.abort();
  if (callerSignal) {
    if (callerSignal.aborted) controller.abort();
    else callerSignal.addEventListener("abort", onCallerAbort, { once: true });
  }
  if (timeoutMs > 0) {
    timer = setTimeout(() => {
      timedOut = true;
      controller.abort();
    }, timeoutMs);
  }

  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (timedOut) throw new TimeoutError(timeoutMs);
    throw err;
  } finally {
    if (timer) clearTimeout(timer);
    callerSignal?.removeEventListener("abort", onCallerAbort);
  }
}

async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  reqOpts: RequestOptions = {},
  parseJson = true,
): Promise<T> {
  const url = `${API_BASE}${path}`;
  const method = (options.method ?? "GET").toUpperCase();
  const timeoutMs = reqOpts.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const retries = reqOpts.retries ?? defaultRetries(method);
  const retryBaseMs = reqOpts.retryBaseMs ?? DEFAULT_RETRY_BASE_MS;
  const callerSignal = reqOpts.signal;

  const init: RequestInit = {
    ...options,
    headers: { "Content-Type": "application/json", ...options.headers },
  };

  let attempt = 0;
  // eslint-disable-next-line no-constant-condition
  while (true) {
    try {
      const resp = await fetchOnce(url, init, timeoutMs, callerSignal);
      if (!resp.ok) {
        // Retry transient server statuses; surface 4xx (and exhausted 5xx) as ApiError.
        if (attempt < retries && isTransientStatus(resp.status)) {
          attempt += 1;
          await delay(backoff(attempt, retryBaseMs), callerSignal);
          continue;
        }
        throw new ApiError(resp.status, await resp.text());
      }
      // DELETE (and other no-content) responses skip body parsing — a 204 has
      // no JSON to parse, matching the previous apiDelete behavior.
      return (parseJson ? await resp.json() : undefined) as T;
    } catch (err) {
      // A caller abort is intentional — never retry, never wrap.
      if (callerSignal?.aborted || (isAbort(err) && !(err instanceof TimeoutError))) {
        throw err;
      }
      // Transient network/timeout failure: retry with backoff if budget remains.
      const transient = err instanceof TypeError || err instanceof TimeoutError;
      if (transient && attempt < retries) {
        attempt += 1;
        await delay(backoff(attempt, retryBaseMs), callerSignal);
        continue;
      }
      throw err;
    }
  }
}

function backoff(attempt: number, baseMs: number): number {
  return Math.min(baseMs * 2 ** (attempt - 1), MAX_RETRY_DELAY_MS);
}

export async function apiGet<T>(
  path: string,
  reqOpts?: RequestOptions,
): Promise<T> {
  return apiFetch<T>(path, { method: "GET" }, reqOpts);
}

export async function apiPost<T>(
  path: string,
  body?: unknown,
  reqOpts?: RequestOptions,
): Promise<T> {
  return apiFetch<T>(
    path,
    {
      method: "POST",
      body: body != null ? JSON.stringify(body) : undefined,
    },
    reqOpts,
  );
}

export async function apiPut<T>(
  path: string,
  body?: unknown,
  reqOpts?: RequestOptions,
): Promise<T> {
  return apiFetch<T>(
    path,
    {
      method: "PUT",
      body: body != null ? JSON.stringify(body) : undefined,
    },
    reqOpts,
  );
}

export async function apiPatch<T>(
  path: string,
  body?: unknown,
  reqOpts?: RequestOptions,
): Promise<T> {
  return apiFetch<T>(
    path,
    {
      method: "PATCH",
      body: body != null ? JSON.stringify(body) : undefined,
    },
    reqOpts,
  );
}

export async function apiDelete(
  path: string,
  reqOpts?: RequestOptions,
): Promise<void> {
  await apiFetch<void>(path, { method: "DELETE" }, reqOpts, false);
}

export interface EngineWarmup {
  /** idle | running | done | failed | off */
  state: string;
  seconds: number | null;
  detail: string | null;
  /** True when the Rust core is installed: runs do not wait for this compile. */
  background?: boolean;
}

export interface HealthResponse {
  status: string;
  version: string;
  /** Startup compile of the engine core (`photontest warmup`). */
  engine_warmup?: EngineWarmup;
  /** False when the backend serves no live routes (no launcher capability). */
  live_routes?: boolean;
}

export async function checkHealth(): Promise<HealthResponse> {
  return apiGet<HealthResponse>("/health");
}
