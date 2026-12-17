import { describe, it, expect, beforeEach } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import ThemeToggle from "../ThemeToggle";
import { useThemeStore } from "@/stores/themeStore";

beforeEach(() => {
  useThemeStore.setState({ theme: "dark" });
});

describe("ThemeToggle", () => {
  it("shows current theme label", () => {
    render(<ThemeToggle />);
    expect(screen.getByText("Dark")).toBeTruthy();
  });

  it("toggles theme on click", () => {
    render(<ThemeToggle />);
    fireEvent.click(screen.getByRole("button"));
    expect(useThemeStore.getState().theme).toBe("light");
  });

  it("shows light label after toggle", () => {
    useThemeStore.setState({ theme: "light" });
    render(<ThemeToggle />);
    expect(screen.getByText("Light")).toBeTruthy();
  });
});
