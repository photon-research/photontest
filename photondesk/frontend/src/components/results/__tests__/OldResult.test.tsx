import { beforeEach, describe, expect, it, vi } from "vitest";
import { act, render, screen } from "@testing-library/react";

const api = vi.hoisted(() => ({ getCorrections: vi.fn() }));
vi.mock("@/api/scriptReports", () => api);

import OldResult from "../OldResult";
import type { RunResult } from "@/types/run";

const run = (over = {}) => ({ id: "r1", session_id: "s1", kind: "rts_test", ...over }) as RunResult;
const settle = () => act(async () => {});
const NOTE = { r1: { made_with: "0.10.6", said: ["0.11.0: MAE and MFE in a rule were always 0."] } };

describe("OldResult", () => {
  beforeEach(() => { api.getCorrections.mockReset().mockResolvedValue(null); });

  it("says nothing about a run that no correction concerns", async () => {
    api.getCorrections.mockResolvedValue(NOTE);
    const { container } = render(<OldResult run={run({ id: "r2" })} />);
    await settle();
    expect(container.innerHTML).toBe("");
  });

  it.each([["rts_test", "Test"], [null, "Run"]])("names the correction and the button of the page that tests again (%s)", async (kind, button) => {
    api.getCorrections.mockResolvedValue(NOTE);
    render(<OldResult run={run({ kind })} />);
    await settle();
    expect(screen.getByRole("note").textContent).toContain("Made with PhotonTest 0.10.6. Corrected since, and this run uses it:0.11.0: MAE and MFE");
    expect(screen.getByText(new RegExp(`^Press ${button} to see whether it changes\\.`))).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });
});
