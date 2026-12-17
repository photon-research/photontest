import { beforeEach, describe, expect, it, vi } from "vitest";

import { useAgentStore } from "../agentStore";

vi.mock("@/api/agent", () => ({
  sendAgentMessage: vi.fn(),
  getAgentHistory: vi.fn(),
  clearAgentHistory: vi.fn(),
}));

import * as agentApi from "@/api/agent";

const mockedApi = vi.mocked(agentApi);

describe("agentStore", () => {
  beforeEach(() => {
    useAgentStore.getState().stopWaiting();
    useAgentStore.setState({
      messages: {},
      sending: false,
      activeSessionId: null,
    });
    vi.clearAllMocks();
  });

  it("loads bounded server history for the selected session", async () => {
    const history = [
      {
        id: "m1",
        session_id: "s1",
        role: "assistant" as const,
        content: "Existing explanation",
        created_at: "2026-01-01T00:00:00Z",
      },
    ];
    mockedApi.getAgentHistory.mockResolvedValue(history);

    await useAgentStore.getState().loadHistory("s1");

    expect(useAgentStore.getState().messages.s1).toEqual(history);
  });

  it("uses one non-retrying request with no client timeout", async () => {
    mockedApi.sendAgentMessage.mockResolvedValue({
      message: {
        id: "m2",
        session_id: "s1",
        role: "assistant",
        content: "Read-only explanation",
        created_at: "2026-01-01T00:00:01Z",
      },
    });

    await useAgentStore.getState().sendMessage("s1", "Explain this session");

    expect(mockedApi.sendAgentMessage).toHaveBeenCalledTimes(1);
    expect(mockedApi.sendAgentMessage).toHaveBeenCalledWith(
      "s1",
      "Explain this session",
      expect.objectContaining({ timeoutMs: 0, signal: expect.any(AbortSignal) }),
    );
    expect(useAgentStore.getState().messages.s1?.map((item) => item.role)).toEqual([
      "user",
      "assistant",
    ]);
    expect(useAgentStore.getState().sending).toBe(false);
  });

  it("does not let an aborted old request clear a newer request's busy state", async () => {
    let rejectFirst: ((error: Error) => void) | undefined;
    let resolveSecond: ((response: Awaited<ReturnType<typeof agentApi.sendAgentMessage>>) => void) | undefined;
    mockedApi.sendAgentMessage
      .mockImplementationOnce((_sessionId, _message, options) => new Promise((_, reject) => {
        rejectFirst = reject;
        options?.signal?.addEventListener("abort", () => {
          const error = new Error("aborted");
          error.name = "AbortError";
          reject(error);
        });
      }))
      .mockImplementationOnce(() => new Promise((resolve) => {
        resolveSecond = resolve;
      }));

    const first = useAgentStore.getState().sendMessage("s1", "first");
    useAgentStore.getState().stopWaiting();
    const second = useAgentStore.getState().sendMessage("s1", "second");

    rejectFirst?.(new Error("aborted"));
    await first;
    expect(useAgentStore.getState().sending).toBe(true);

    resolveSecond?.({
      message: {
        id: "m2",
        session_id: "s1",
        role: "assistant",
        content: "done",
        created_at: "2026-01-01T00:00:01Z",
      },
    });
    await second;
    expect(useAgentStore.getState().sending).toBe(false);
  });

  it("clears local history only after the server accepts deletion", async () => {
    mockedApi.clearAgentHistory.mockResolvedValue(undefined);
    useAgentStore.setState({
      messages: {
        s1: [{
          id: "m1",
          session_id: "s1",
          role: "user",
          content: "hello",
          created_at: "2026-01-01T00:00:00Z",
        }],
      },
    });

    await useAgentStore.getState().clearHistory("s1");

    expect(mockedApi.clearAgentHistory).toHaveBeenCalledWith("s1");
    expect(useAgentStore.getState().messages.s1).toEqual([]);
  });
});
