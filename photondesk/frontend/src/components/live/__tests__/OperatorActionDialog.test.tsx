import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { ApiError } from "@/api/client";
import OperatorActionDialog from "../OperatorActionDialog";

const validateDeployment = vi.hoisted(() => vi.fn());
vi.mock("@/api/live", () => ({ validateDeployment }));

describe("OperatorActionDialog", () => {
  it("sends the trimmed reason and closes on success", async () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();
    render(<OperatorActionDialog action="disable" target="Crypto · binance / acct" onConfirm={onConfirm} onClose={onClose} />);
    expect(screen.getByRole("dialog", { name: "Disable deployment" })).toBeTruthy();
    fireEvent.change(screen.getByLabelText(/Reason/), { target: { value: "  check drift  " } });
    fireEvent.click(screen.getByRole("button", { name: "Disable" }));
    await vi.waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(onConfirm).toHaveBeenCalledWith("disable", "check drift", undefined);
  });

  it("keeps the dialog open and shows the daemon's refusal", async () => {
    const onConfirm = vi.fn().mockRejectedValue(new Error('409: {"detail":"Kill switch is active"}'));
    const onClose = vi.fn();
    render(<OperatorActionDialog action="enable" target="t" onConfirm={onConfirm} onClose={onClose} />);
    fireEvent.click(screen.getByRole("button", { name: "Enable" }));
    expect(await screen.findByRole("alert")).toHaveProperty("textContent", "The daemon refused: Kill switch is active");
    expect(onClose).not.toHaveBeenCalled();
  });

  it("says REAL orders for a live enable", () => {
    render(<OperatorActionDialog action="enable" live target="t" onConfirm={vi.fn()} onClose={vi.fn()} />);
    expect(screen.getByRole("dialog", { name: "Enable LIVE deployment" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Enable LIVE trading" })).toBeTruthy();
  });

  it("renders nothing without an action", () => {
    const { container } = render(<OperatorActionDialog action={null} target="t" onConfirm={vi.fn()} onClose={vi.fn()} />);
    expect(container.textContent).toBe("");
  });

  it("starts a script only with the list it showed, and a refused start needs a new one", async () => {
    validateDeployment.mockResolvedValue({
      problems: [], warnings: ["Short history"],
      script: { fingerprint: "f1", trades: { Dip: ["SPY", "TLT"] }, notes: ["The account is worth 100,000 now."] },
    });
    const onConfirm = vi.fn().mockRejectedValue(new Error('409: {"detail":"The script changed after you read the list."}'));
    render(<OperatorActionDialog action="enable" scriptId="d1" target="t" onConfirm={onConfirm} onClose={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Enable" })).toHaveProperty("disabled", true);
    expect((await screen.findByTestId("script-trades")).textContent).toBe(
      "Dip may buy: SPY, TLTShort historyThe account is worth 100,000 now.");
    fireEvent.click(screen.getByRole("button", { name: "Start on paper" }));
    expect((await screen.findByRole("alert")).textContent).toContain("changed after you read the list");
    expect(onConfirm).toHaveBeenCalledWith("enable", "", "f1");
    expect(screen.getByRole("button", { name: "Enable" })).toHaveProperty("disabled", true);
  });

  it("lists every problem of a script and starts nothing", async () => {
    validateDeployment.mockResolvedValue({
      problems: [{ where: "book.rts:7", problem: "This script may borrow.", fix: "Add AccountType: Cash." },
        { where: "account_ref", problem: "The account has positions.", fix: "Close them first." }],
      warnings: [], script: null,
    });
    render(<OperatorActionDialog action="enable" scriptId="d1" target="t" onConfirm={vi.fn()} onClose={vi.fn()} />);
    expect((await screen.findByTestId("check-problems")).children).toHaveLength(2);
    expect(screen.getByRole("button", { name: "Enable" })).toHaveProperty("disabled", true);
  });

  it("says it is starting, and a start that outlasts the wait is no refusal", async () => {
    let fail: (e: Error) => void = () => {};
    const onConfirm = vi.fn(() => new Promise<void>((_, reject) => { fail = reject; }));
    render(<OperatorActionDialog action="enable" target="t" onConfirm={onConfirm} onClose={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Enable" }));
    expect((await screen.findByRole("status")).textContent).toBe("Starting, this can take a minute.");
    fail(new ApiError(504, '{"detail":"live daemon did not answer within 120 s; the action may still be running."}'));
    expect((await screen.findByRole("alert")).textContent).toBe("live daemon did not answer within 120 s; the action may still be running.");
  });
});
