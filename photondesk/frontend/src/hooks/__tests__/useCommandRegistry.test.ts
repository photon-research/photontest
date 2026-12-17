import { describe, it, expect, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import { useCommandRegistry, type Command } from "../useCommandRegistry";

describe("useCommandRegistry", () => {
  it("starts with given commands", () => {
    const { result } = renderHook(() => useCommandRegistry([]));
    expect(result.current.commands).toEqual([]);
  });

  it("accepts initial commands", () => {
    const cmds: Command[] = [
      { id: "test", label: "Test Command", action: vi.fn() },
    ];
    const { result } = renderHook(() => useCommandRegistry(cmds));
    expect(result.current.commands).toHaveLength(1);
  });

  it("filters commands by query", () => {
    const cmds: Command[] = [
      { id: "new-session", label: "New Session", action: vi.fn() },
      { id: "open-data", label: "Open Data Explorer", action: vi.fn() },
      { id: "toggle-agent", label: "Toggle Agent Panel", action: vi.fn() },
    ];
    const { result } = renderHook(() => useCommandRegistry(cmds));
    const filtered = result.current.search("session");
    expect(filtered).toHaveLength(1);
    expect(filtered[0].id).toBe("new-session");
  });

  it("search is case-insensitive", () => {
    const cmds: Command[] = [
      { id: "new", label: "New Session", action: vi.fn() },
    ];
    const { result } = renderHook(() => useCommandRegistry(cmds));
    expect(result.current.search("NEW")).toHaveLength(1);
    expect(result.current.search("session")).toHaveLength(1);
  });

  it("search matches keywords", () => {
    const cmds: Command[] = [
      { id: "ws1", label: "Workspace 1", action: vi.fn(), keywords: ["switch", "alt+1"] },
    ];
    const { result } = renderHook(() => useCommandRegistry(cmds));
    expect(result.current.search("switch")).toHaveLength(1);
    expect(result.current.search("alt")).toHaveLength(1);
  });
});
