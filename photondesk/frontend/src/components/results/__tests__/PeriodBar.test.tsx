import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import PeriodBar from "../PeriodBar";
import { resolveWindow } from "@/utils/resultPeriod";

const dates = Array.from({ length: 500 }, (_, i) => new Date(Date.UTC(2023, 0, 1 + i)).toISOString().slice(0, 10));
const series = { dates, curves: { Combined: dates.map(() => 1) } };

describe("PeriodBar", () => {
  it("offers the presets the run is long enough for and names the window", () => {
    const onChange = vi.fn();
    const period = { kind: "1y" as const };
    render(<PeriodBar period={period} window={resolveWindow(period, series)} dates={dates} onChange={onChange} />);
    expect(screen.getByRole("radio", { name: "3Y" }).hasAttribute("disabled")).toBe(true);
    expect(screen.getByRole("radio", { name: "1Y" }).getAttribute("aria-checked")).toBe("true");
    expect(screen.getByTestId("period-span").textContent).toBe("2023-05-15 → 2024-05-14");
    expect(screen.getByTestId("period-span").getAttribute("title")).toBe("366 bars");
    fireEvent.click(screen.getByRole("radio", { name: "YTD" }));
    expect(onChange).toHaveBeenCalledWith({ kind: "ytd" });
  });

  it("shows a custom range with a way back to the whole run", () => {
    const onChange = vi.fn();
    const period = { kind: "custom" as const, start: "2023-02-01", end: "2023-02-10" };
    render(<PeriodBar period={period} window={resolveWindow(period, series)} dates={dates} onChange={onChange} />);
    expect(screen.getByTestId("period-custom").textContent).toContain("2023-02-01 → 2023-02-10");
    fireEvent.click(screen.getByRole("button", { name: "Back to the whole run" }));
    expect(onChange).toHaveBeenCalledWith({ kind: "all" });
  });

  it("offers the unseen days of a frozen script once there are some", () => {
    const onChange = vi.fn();
    const bar = (unseen: string) => <PeriodBar period={{ kind: "all" }} window={null} dates={dates} unseenFrom={unseen} onChange={onChange} />;
    const { rerender } = render(bar("2024-05-15"));
    expect(screen.queryByRole("button", { name: "Unseen" })).toBeNull();
    rerender(bar("2024-05-01"));
    fireEvent.click(screen.getByRole("button", { name: "Unseen" }));
    expect(onChange).toHaveBeenCalledWith({ kind: "custom", start: "2024-05-01", end: "2024-05-14" });
  });

  it("offers the days with real prices alone when the run starts on simulated history", () => {
    const onChange = vi.fn();
    const bar = (until: string) => <PeriodBar period={{ kind: "all" }} window={null} dates={dates} simulatedUntil={until} onChange={onChange} />;
    const { rerender } = render(bar("2022-12-31"));
    expect(screen.queryByRole("button", { name: "Real prices" })).toBeNull();
    rerender(bar("2023-03-01"));
    fireEvent.click(screen.getByRole("button", { name: "Real prices" }));
    expect(onChange).toHaveBeenCalledWith({ kind: "custom", start: "2023-03-02", end: "2024-05-14" });
  });
});
