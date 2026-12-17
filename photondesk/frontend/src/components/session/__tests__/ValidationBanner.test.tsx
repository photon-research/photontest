import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import ValidationBanner from "../ValidationBanner";

describe("ValidationBanner", () => {
  it("renders nothing when no errors or warnings", () => {
    const { container } = render(
      <ValidationBanner errors={[]} warnings={[]} onDismiss={vi.fn()} />
    );
    expect(container.firstChild).toBeNull();
  });

  it("renders errors with red styling", () => {
    render(
      <ValidationBanner
        errors={[{ message: "Missing entry_setup" }]}
        warnings={[]}
        onDismiss={vi.fn()}
      />
    );
    expect(screen.getByText("Missing entry_setup")).toBeTruthy();
    expect(screen.getByText("Validation errors")).toBeTruthy();
  });

  it("renders warnings with amber styling", () => {
    render(
      <ValidationBanner
        errors={[]}
        warnings={[{ message: "quantity > 1 for percent" }]}
        onDismiss={vi.fn()}
      />
    );
    expect(screen.getByText(/quantity/)).toBeTruthy();
    expect(screen.getByText("Warnings")).toBeTruthy();
  });

  it("calls onDismiss when X clicked", () => {
    const onDismiss = vi.fn();
    render(
      <ValidationBanner
        errors={[{ message: "err" }]}
        warnings={[]}
        onDismiss={onDismiss}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: /dismiss/i }));
    expect(onDismiss).toHaveBeenCalled();
  });

  it("shows errors heading when both errors and warnings present", () => {
    render(
      <ValidationBanner
        errors={[{ message: "err" }]}
        warnings={[{ message: "warn" }]}
        onDismiss={vi.fn()}
      />
    );
    expect(screen.getByText("Validation errors")).toBeTruthy();
    expect(screen.getByText("err")).toBeTruthy();
    expect(screen.getByText("warn")).toBeTruthy();
  });
});
