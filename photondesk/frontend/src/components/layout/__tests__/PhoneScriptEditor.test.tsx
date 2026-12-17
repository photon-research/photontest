import { describe, it, expect, vi, beforeEach } from "vitest";
import { render, screen, fireEvent, waitFor } from "@testing-library/react";

const sessionsApi = vi.hoisted(() => ({
  getSessionFile: vi.fn(),
  saveSessionFile: vi.fn(),
  updateSessionSource: vi.fn(),
  reloadSessionFile: vi.fn(),
  compareSessionFile: vi.fn(),
}));
vi.mock("@/api/sessions", () => sessionsApi);
vi.mock("@/components/session/RtsSourceEditor", () => ({
  default: (props: { value: string; onChange: (v: string) => void; readOnly?: boolean }) => (
    <textarea aria-label="Script" data-readonly={props.readOnly ? "1" : "0"} value={props.value} onChange={(e) => props.onChange(e.target.value)} />
  ),
}));

import PhoneScriptEditor from "../PhoneScriptEditor";
import type { Session } from "@/types/session";

const base = { id: "s1", name: "Trend", source_format: "rts", source_text: "Strategy: A\n" } as Session;

describe("PhoneScriptEditor", () => {
  beforeEach(() => vi.resetAllMocks());

  it("edits a script with a file and saves it to the file", async () => {
    const session = { ...base, origin_path: "/w/trend.rts", origin_file: { sha256: "abc" } } as Session;
    sessionsApi.getSessionFile.mockResolvedValue({ state: "same", disk_text: "Strategy: A\n", sha256: "abc", encoding: "utf-8", path: "/w/trend.rts" });
    sessionsApi.saveSessionFile.mockResolvedValue({ status: "saved", session: { ...session, origin_file: { sha256: "def", encoding: "utf-8" } } });
    render(<PhoneScriptEditor session={session} />);
    const editor = screen.getByLabelText("Script");
    expect(editor.getAttribute("data-readonly")).toBe("0");
    await waitFor(() => expect(screen.getByTestId("phone-save-state").textContent).toBe("Saved"));
    fireEvent.change(editor, { target: { value: "Strategy: B\n" } });
    expect(screen.getByTestId("phone-save-state").textContent).toBe("Unsaved");
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(sessionsApi.saveSessionFile).toHaveBeenCalledWith("s1", "Strategy: B\n", { baseSha: "abc" }));
    await waitFor(() => expect(screen.getByTestId("phone-save-state").textContent).toBe("Saved"));
  });

  it("saves a script without a file to its portfolio", async () => {
    sessionsApi.updateSessionSource.mockResolvedValue({ ...base, source_text: "Strategy: C\n" });
    render(<PhoneScriptEditor session={{ ...base, origin_path: null }} />);
    expect(screen.getByRole("button", { name: "Save" }).hasAttribute("disabled")).toBe(true);
    fireEvent.change(screen.getByLabelText("Script"), { target: { value: "Strategy: C\n" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(sessionsApi.updateSessionSource).toHaveBeenCalledWith("s1", { source_text: "Strategy: C\n", source_format: "rts" }));
    await waitFor(() => expect(screen.getByTestId("phone-save-state").textContent).toBe("Saved"));
    expect(sessionsApi.saveSessionFile).not.toHaveBeenCalled();
  });

  it("says why a save failed", async () => {
    sessionsApi.updateSessionSource.mockRejectedValue(new Error("offline"));
    render(<PhoneScriptEditor session={{ ...base, origin_path: null }} />);
    fireEvent.change(screen.getByLabelText("Script"), { target: { value: "Strategy: D\n" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(screen.getByTestId("phone-save-error").textContent).toBe("Could not save."));
    expect(screen.getByTestId("phone-save-state").textContent).toBe("Save failed");
  });

  it("shows Keep mine and Load theirs when the file changed elsewhere", async () => {
    const session = { ...base, origin_path: "/w/trend.rts", origin_file: { sha256: "abc" } } as Session;
    sessionsApi.getSessionFile.mockResolvedValue({ state: "changed", disk_text: "theirs", sha256: "zzz", encoding: "utf-8", path: "/w/trend.rts" });
    render(<PhoneScriptEditor session={session} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Keep mine" })).toBeTruthy());
    expect(screen.getByRole("button", { name: "Load theirs" })).toBeTruthy();
  });

  it("Test runs the text in the editor and is off while a test runs (G4)", () => {
    const onTest = vi.fn();
    const { rerender } = render(<PhoneScriptEditor session={{ ...base, origin_path: null }} onTest={onTest} />);
    fireEvent.change(screen.getByLabelText("Script"), { target: { value: "Strategy: D\n" } });
    fireEvent.click(screen.getByTestId("phone-test"));
    expect(onTest).toHaveBeenCalledWith("Strategy: D\n");
    rerender(<PhoneScriptEditor session={{ ...base, origin_path: null }} onTest={onTest} testing />);
    expect(screen.getByTestId("phone-test").hasAttribute("disabled")).toBe(true);
  });
});
