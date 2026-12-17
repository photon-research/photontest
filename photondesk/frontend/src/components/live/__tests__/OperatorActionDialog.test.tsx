import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import OperatorActionDialog from "../OperatorActionDialog";

describe("OperatorActionDialog", () => {
  it("sends the trimmed reason and closes on success", async () => {
    const onConfirm = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();
    render(<OperatorActionDialog action="halt" target="Crypto · binance / acct" onConfirm={onConfirm} onClose={onClose} />);
    expect(screen.getByRole("dialog", { name: "Halt deployment" })).toBeTruthy();
    fireEvent.change(screen.getByLabelText(/Reason/), { target: { value: "  check drift  " } });
    fireEvent.click(screen.getByRole("button", { name: "Halt" }));
    await vi.waitFor(() => expect(onClose).toHaveBeenCalled());
    expect(onConfirm).toHaveBeenCalledWith("halt", "check drift");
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
});
