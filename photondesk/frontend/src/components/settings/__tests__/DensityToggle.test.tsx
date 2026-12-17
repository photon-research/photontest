import { describe, it, expect, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import DensityToggle from "../DensityToggle";
import { useSettingsStore } from "@/stores/settingsStore";

beforeEach(() => {
  useSettingsStore.getState().setDensity("comfortable");
});

describe("DensityToggle (L6)", () => {
  it("shows the current density label", () => {
    render(<DensityToggle />);
    expect(screen.getByText("Comfortable")).toBeTruthy();
  });

  it("toggles density on click", () => {
    render(<DensityToggle />);
    fireEvent.click(screen.getByRole("button"));
    expect(useSettingsStore.getState().density).toBe("compact");
  });

  it("reflects the compact label after toggle", () => {
    useSettingsStore.getState().setDensity("compact");
    render(<DensityToggle />);
    expect(screen.getByText("Compact")).toBeTruthy();
  });
});
