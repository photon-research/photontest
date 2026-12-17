import { describe, it, expect, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import EditorPreferencesSection from "../EditorPreferencesSection";
import { useSettingsStore } from "@/stores/settingsStore";

beforeEach(() => {
  useSettingsStore.getState().setSourceFirst(false);
});

describe("EditorPreferencesSection (X1)", () => {
  it("renders an unchecked source-first toggle by default", () => {
    render(<EditorPreferencesSection />);
    const checkbox = screen.getByLabelText(/source.first/i) as HTMLInputElement;
    expect(checkbox.checked).toBe(false);
  });

  it("toggling the checkbox persists the source-first preference", () => {
    render(<EditorPreferencesSection />);
    const checkbox = screen.getByLabelText(/source.first/i) as HTMLInputElement;
    fireEvent.click(checkbox);
    expect(useSettingsStore.getState().sourceFirst).toBe(true);
    expect((screen.getByLabelText(/source.first/i) as HTMLInputElement).checked).toBe(true);
  });

  it("sets how many earlier runs a run lands next to (default 3, clamped)", () => {
    useSettingsStore.setState({ loopRuns: 3 });
    render(<EditorPreferencesSection />);
    const input = screen.getByLabelText("Previous versions shown after a run") as HTMLInputElement;
    expect(input.value).toBe("3");
    fireEvent.change(input, { target: { value: "5" } });
    expect(useSettingsStore.getState().loopRuns).toBe(5);
    fireEvent.change(input, { target: { value: "40" } });
    expect(useSettingsStore.getState().loopRuns).toBe(11);
  });

  it("has no fold-after-run switch: the editor stays as the user left it (G3)", () => {
    render(<EditorPreferencesSection />);
    expect(screen.queryByLabelText(/fold the editor after a run/i)).toBeNull();
  });
});
