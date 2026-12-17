import { describe, it, expect, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import AccessibilitySection from "../AccessibilitySection";
import { useSettingsStore } from "@/stores/settingsStore";

beforeEach(() => {
  useSettingsStore.getState().setColorBlindSafe(false);
});

describe("AccessibilitySection (L12)", () => {
  it("renders an unchecked colorblind-safe toggle by default", () => {
    render(<AccessibilitySection />);
    const checkbox = screen.getByLabelText(/colou?r.?blind/i) as HTMLInputElement;
    expect(checkbox.checked).toBe(false);
  });

  it("toggling the checkbox persists the colorblind-safe preference", () => {
    render(<AccessibilitySection />);
    const checkbox = screen.getByLabelText(/colou?r.?blind/i) as HTMLInputElement;
    fireEvent.click(checkbox);
    expect(useSettingsStore.getState().colorBlindSafe).toBe(true);
    expect(
      (screen.getByLabelText(/colou?r.?blind/i) as HTMLInputElement).checked,
    ).toBe(true);
  });
});
