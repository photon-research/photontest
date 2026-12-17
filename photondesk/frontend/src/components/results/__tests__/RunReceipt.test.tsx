import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import RunReceipt from "../RunReceipt";

describe("RunReceipt", () => {
  it("shows and copies the immutable receipt", async () => {
    const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue(undefined);
    render(<RunReceipt receipt={{ schema_version: "photontest.run-receipt.v1", run_id: "r1" }} />);

    fireEvent.click(screen.getByText("Reproducibility receipt"));
    fireEvent.click(screen.getByRole("button", { name: "Copy receipt" }));

    expect(writeText).toHaveBeenCalledWith(expect.stringContaining("photontest.run-receipt.v1"));
    expect(await screen.findByText("Copied")).toBeTruthy();
  });
});
