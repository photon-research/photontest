import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import SweepForm from "../SweepForm";
import { NUMBERS } from "./fixtures";

describe("SweepForm", () => {
  it("starts a random sweep of the chosen numbers, keeping whole numbers whole", () => {
    const onStart = vi.fn();
    render(<SweepForm numbers={NUMBERS} scriptPath="/s/book.rts" onStart={onStart} />);
    const start = screen.getByTestId("sweep-start") as HTMLButtonElement;
    expect(start.disabled).toBe(true);
    expect(screen.getByText("Choose at least one number")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Vary data · fast"));
    fireEvent.click(screen.getByLabelText("Vary settings · accountsize"));
    expect(screen.getByText("10 variants")).toBeTruthy();
    fireEvent.click(start);
    expect(onStart).toHaveBeenCalledWith({
      numbers: ["data.fast@10:17", "settings.accountsize@8:18"], mode: "random", seed: 1, workers: 2, pct: 20, n: 10,
      // 10 ± 20 % as whole numbers; the account size range is too wide to list and stays continuous.
      values: { "data.fast@10:17": [8, 9, 10, 11, 12] },
    });
  });

  it("counts every combination for even steps and refuses more than 10,000", () => {
    const onStart = vi.fn();
    render(<SweepForm numbers={NUMBERS} onStart={onStart} />);
    fireEvent.click(screen.getByRole("radio", { name: "Even steps" }));
    fireEvent.click(screen.getByLabelText("Vary data · fast"));
    fireEvent.click(screen.getByLabelText("Vary data · slow"));
    fireEvent.change(screen.getByLabelText("Steps per number"), { target: { value: "3" } });
    expect(screen.getByText("9 variants")).toBeTruthy();
    fireEvent.click(screen.getByTestId("sweep-start"));
    expect(onStart).toHaveBeenLastCalledWith({ numbers: ["data.fast@10:17", "data.slow@11:17"], mode: "pct", seed: 1, workers: 2, pct: 20, n: 3 });
    fireEvent.click(screen.getByLabelText("Vary settings · accountsize"));
    fireEvent.change(screen.getByLabelText("Steps per number"), { target: { value: "201" } });
    expect(screen.getByText(/too many/)).toBeTruthy();
    expect((screen.getByTestId("sweep-start") as HTMLButtonElement).disabled).toBe(true);
  });

  it("counts even steps of a small whole number once each", () => {
    render(<SweepForm numbers={NUMBERS} onStart={vi.fn()} />);
    fireEvent.click(screen.getByRole("radio", { name: "Even steps" }));
    fireEvent.click(screen.getByLabelText("Vary data · fast"));
    expect(screen.getByText("5 variants")).toBeTruthy(); // 10 steps of 10 ± 20 % are 8, 9, 10, 11 and 12
  });

  it("sends typed values in My values mode and jumps to a number's line", () => {
    const onStart = vi.fn();
    const onJump = vi.fn();
    render(<SweepForm numbers={NUMBERS} onStart={onStart} onJump={onJump} />);
    fireEvent.click(screen.getByRole("radio", { name: "My values" }));
    fireEvent.click(screen.getByLabelText("Vary data · slow"));
    fireEvent.change(screen.getByLabelText("Values to try for data · slow"), { target: { value: "30, 40 50" } });
    expect(screen.getByText("3 variants")).toBeTruthy();
    fireEvent.click(screen.getByTestId("sweep-start"));
    expect(onStart).toHaveBeenCalledWith({ numbers: ["data.slow@11:17"], mode: "list", seed: 1, workers: 2, values: { "data.slow@11:17": [30, 40, 50] } });
    fireEvent.click(screen.getAllByRole("button", { name: "line 11" })[0]);
    expect(onJump).toHaveBeenCalledWith(NUMBERS[1]);
  });

  it("counts a random sweep of whole numbers as at most every combination once", () => {
    render(<SweepForm numbers={NUMBERS} onStart={vi.fn()} />);
    fireEvent.click(screen.getByLabelText("Vary data · fast"));
    fireEvent.change(screen.getByLabelText("Number of variants"), { target: { value: "50" } });
    // 10 ± 20 % as whole numbers is 8..12: five distinct variants.
    expect(screen.getByText("5 variants")).toBeTruthy();
  });
});
