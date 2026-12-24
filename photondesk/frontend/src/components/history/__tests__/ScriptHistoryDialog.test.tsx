import { beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import ScriptHistoryDialog from "../ScriptHistoryDialog";
import * as api from "@/api/scriptHistory";
import { useScriptHistoryStore } from "@/stores/scriptHistoryStore";
import type { ScriptHistory, VersionCompare } from "@/types/scriptHistory";

vi.mock("@/api/scriptHistory", () => ({
  listVersions: vi.fn(),
  compareVersions: vi.fn(),
  restoreVersion: vi.fn(),
  setVersionMeta: vi.fn(),
}));

const run = (id: string, n: number, finished: string, cagr: number) => ({
  id, session_id: "s1", run_number: n, finished_at: finished, cagr, max_dd: 8.1, sharpe: 1.2,
});

const HISTORY: ScriptHistory = {
  path: "/scripts/trend.rts",
  versions: [
    { number: 2, commit: "c2", created_at: "2026-11-14T06:00:00Z", editor: "desk", detail: "", tags: [], note: "",
      run: null, edited_run: run("r3", 3, "2026-11-14T06:10:00Z", 0.2) },
    { number: 1, commit: "c1", created_at: "2026-11-14T05:00:00Z", editor: "outside edit", detail: "", tags: ["base"], note: "first",
      run: run("r1", 1, "2026-11-14T05:10:00Z", 0.123), edited_run: null },
  ],
};

const COMPARE: VersionCompare = {
  a: HISTORY.versions[1], b: HISTORY.versions[0],
  lines: [{ op: "del", a: 3, text: "Quantity: 10" }, { op: "add", b: 3, text: "Quantity: 20" }],
  added: 1, removed: 1,
  numbers: [{ name: "Trend.Quantity", a: 10, b: 20, a_line: 3, b_line: 3 }],
  numbers_error: null,
  run_a: { id: "r1", session_id: "s1", run_number: 1, metrics: { CAGR: 0.123, Sharpe: 1.2 }, finished_at: null },
  run_b: null,
};

describe("ScriptHistoryDialog", () => {
  beforeEach(() => {
    vi.mocked(api.listVersions).mockResolvedValue(HISTORY);
    vi.mocked(api.compareVersions).mockResolvedValue(COMPARE);
    vi.mocked(api.restoreVersion).mockResolvedValue({ ...HISTORY.versions[1], number: 3, commit: "c3" });
    useScriptHistoryStore.setState({ bySession: {}, loading: {}, error: {} });
  });

  it("lists versions newest first with their runs, tags and unsaved-edit runs", async () => {
    render(<ScriptHistoryDialog sessionId="s1" open dirty={false} onClose={() => {}} onRestored={() => {}} />);
    const rows = await screen.findAllByTestId("history-version");
    expect(rows.map((r) => r.dataset.number)).toEqual(["2", "1"]);
    expect(rows[0].textContent).toContain("Not tested");
    expect(screen.getByTestId("history-edited-run").textContent).toBe(
      "Run #3, unsaved edit of version 2: 20.0% per year · worst fall 8.1% · Sharpe 1.20",
    );
    expect(screen.getByTestId("history-run").textContent).toBe("Run #1: 12.3% per year · worst fall 8.1% · Sharpe 1.20");
    expect(rows[1].textContent).toContain("base");
    expect(rows[1].textContent).toContain("“first”");
  });

  it("compares two ticked versions oldest to newest", async () => {
    render(<ScriptHistoryDialog sessionId="s1" open dirty={false} onClose={() => {}} onRestored={() => {}} />);
    await screen.findAllByTestId("history-version");
    const button = screen.getByTestId("history-compare");
    expect((button as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByLabelText("Compare version 2"));
    fireEvent.click(screen.getByLabelText("Compare version 1"));
    expect(button.textContent).toBe("Compare v1 → v2");
    fireEvent.click(button);
    await screen.findByTestId("version-compare");
    expect(api.compareVersions).toHaveBeenCalledWith("s1", "c1", "c2");
    expect(screen.getByTestId("changed-numbers").textContent).toContain("Trend.Quantity");
    expect(screen.getAllByTestId("compare-run")[1].textContent).toContain("No Test of this version yet.");
  });

  it("restores an old version as a new one, then reloads the editor", async () => {
    const onRestored = vi.fn();
    render(<ScriptHistoryDialog sessionId="s1" open dirty onClose={() => {}} onRestored={onRestored} />);
    await screen.findAllByTestId("history-version");
    fireEvent.click(screen.getByTestId("history-restore"));
    const confirm = screen.getByRole("dialog", { name: "Restore version 1?" });
    expect(confirm.textContent).toContain("unsaved edits");
    fireEvent.click(within(confirm).getByRole("button", { name: "Restore" }));
    await waitFor(() => expect(onRestored).toHaveBeenCalled());
    expect(api.restoreVersion).toHaveBeenCalledWith("s1", "c1");
    expect(api.listVersions).toHaveBeenCalledTimes(2);
  });
});
