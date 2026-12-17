import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, renderHook, waitFor } from "@testing-library/react";
import { useRtsFile } from "../useRtsFile";
import { useRtsScriptStore } from "@/stores/rtsScriptStore";
import type { Session } from "@/types/session";

const session = (text: string, encoding: "utf-8" | "cp1252" = "cp1252") =>
  ({ id: "s1", source_text: text, origin_file: { encoding, newline: "\r\n", mtime_ns: 1, size: 1, sha256: "x" } }) as unknown as Session;

describe("useRtsFile", () => {
  let store: Record<string, ReturnType<typeof vi.fn>>;
  beforeEach(() => {
    store = {
      fileStatus: vi.fn().mockResolvedValue({ state: "same", disk_text: "A", encoding: "cp1252", path: "/a.rts" }),
      saveFile: vi.fn(),
      reloadFile: vi.fn(),
      compareFile: vi.fn(),
    };
    useRtsScriptStore.setState(store);
  });
  afterEach(() => { vi.restoreAllMocks(); });

  const mount = (text: string, onLoaded = vi.fn(), initialSha: string | null = "loaded") =>
    renderHook(({ t }) => useRtsFile({ sessionId: "s1", enabled: true, text: t, initialSha, onLoaded }), { initialProps: { t: text } });

  it("is Saved when the editor matches the file and Unsaved after an edit", async () => {
    const { result, rerender } = mount("A");
    await waitFor(() => expect(result.current.encoding).toBe("cp1252"));
    expect(result.current.saveState).toBe("saved");
    rerender({ t: "AB" });
    expect(result.current.saveState).toBe("unsaved");
  });

  it("saves the editor text and is Saved again", async () => {
    const { result, rerender } = mount("A");
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    rerender({ t: "AB" });
    store.saveFile.mockResolvedValue({ status: "saved", session: session("AB") });
    let written = false;
    await act(async () => { written = await result.current.save(); });
    expect(written).toBe(true);
    expect(store.saveFile).toHaveBeenCalledWith("s1", "AB", { baseSha: "loaded" });
    expect(result.current.saveState).toBe("saved");
  });

  it("shows Changed on disk when the save is refused, then Load theirs", async () => {
    const onLoaded = vi.fn();
    const { result, rerender } = mount("A", onLoaded);
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    rerender({ t: "mine" });
    store.saveFile.mockResolvedValue({ status: "changed_on_disk", disk_text: "theirs" });
    await act(async () => { await result.current.save(); });
    expect(result.current.saveState).toBe("changed");
    expect(result.current.fileState).toBe("changed");
    store.reloadFile.mockResolvedValue(session("theirs"));
    await act(async () => { await result.current.loadTheirs(); });
    expect(onLoaded).toHaveBeenCalled();
    rerender({ t: "theirs" });
    expect(result.current.saveState).toBe("saved");
  });

  it("asks before converting to UTF-8 and keeps mine with force", async () => {
    const { result } = mount("A");
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    store.saveFile.mockResolvedValue({ status: "needs_utf8", chars: ["✓"], encoding: "cp1252" });
    await act(async () => { await result.current.save(); });
    expect(result.current.needsUtf8).toEqual(["✓"]);
    store.saveFile.mockResolvedValue({ status: "saved", session: session("A", "utf-8") });
    await act(async () => { await result.current.convertToUtf8(); });
    expect(store.saveFile).toHaveBeenLastCalledWith("s1", "A", { convertToUtf8: true, baseSha: "loaded" });
    expect(result.current.needsUtf8).toBeNull();
    expect(result.current.encoding).toBe("utf-8");
    await act(async () => { await result.current.keepMine(); });
    expect(store.saveFile).toHaveBeenLastCalledWith("s1", "A", { force: true, baseSha: "x" });
  });

  it("reports a failed write", async () => {
    const { result } = mount("A");
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    store.saveFile.mockRejectedValue(new Error("500: Could not write /a.rts: Permission denied"));
    await act(async () => { await result.current.save(); });
    expect(result.current.saveState).toBe("failed");
    expect(result.current.saveError).toContain("Permission denied");
  });

  it("sees an outside edit when it looks at the file", async () => {
    const { result } = mount("A");
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    store.fileStatus.mockResolvedValue({ state: "changed", disk_text: "B", encoding: "cp1252", path: "/a.rts" });
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    await waitFor(() => expect(result.current.saveState).toBe("changed"));
  });

  it("checks and saves against the file this window read, which moves only on its own save or reload", async () => {
    const { result, rerender } = mount("A");
    await waitFor(() => expect(store.fileStatus).toHaveBeenCalledWith("s1", "loaded"));
    rerender({ t: "AB" });
    store.saveFile.mockResolvedValue({ status: "saved", session: { ...session("AB"), origin_file: { sha256: "mine" } } });
    await act(async () => { await result.current.save(); });
    store.fileStatus.mockClear();
    await act(async () => { window.dispatchEvent(new Event("focus")); });
    await waitFor(() => expect(store.fileStatus).toHaveBeenCalledWith("s1", "mine"));
    store.reloadFile.mockResolvedValue({ ...session("theirs"), origin_file: { sha256: "theirs" } });
    await act(async () => { await result.current.loadTheirs(); });
    store.saveFile.mockClear();
    store.saveFile.mockResolvedValue({ status: "saved", session: session("T") });
    await act(async () => { await result.current.save(); });
    expect(store.saveFile).toHaveBeenCalledWith("s1", "AB", { baseSha: "theirs" });
  });

  it("a session with no record of its file adopts the file it matches", async () => {
    store.fileStatus.mockResolvedValue({ state: "same", disk_text: "A", sha256: "disk", encoding: "cp1252", path: "/a.rts" });
    const { result } = mount("A", vi.fn(), null);
    await waitFor(() => expect(store.fileStatus).toHaveBeenCalledWith("s1", null));
    await waitFor(() => expect(result.current.saveState).toBe("saved"));
    store.saveFile.mockResolvedValue({ status: "saved", session: session("A") });
    await act(async () => { await result.current.save(); });
    expect(store.saveFile).toHaveBeenCalledWith("s1", "A", { baseSha: "disk" });
  });
});
