import { describe, it, expect, vi, beforeEach, afterEach } from "vitest";
import { render, screen, fireEvent, act } from "@testing-library/react";
import ErrorBoundary from "../ErrorBoundary";

function ThrowingChild({ shouldThrow }: { shouldThrow: boolean }) {
  if (shouldThrow) throw new Error("Test crash");
  return <div>Child content</div>;
}

describe("ErrorBoundary", () => {
  // Suppress React error boundary console noise
  const originalError = console.error;
  beforeEach(() => {
    console.error = vi.fn();
  });
  afterEach(() => {
    console.error = originalError;
  });

  it("renders children when no error", () => {
    render(
      <ErrorBoundary>
        <div>Normal content</div>
      </ErrorBoundary>
    );
    expect(screen.getByText("Normal content")).toBeTruthy();
  });

  it("shows fallback when child throws", () => {
    render(
      <ErrorBoundary fallbackLabel="Test Tab">
        <ThrowingChild shouldThrow={true} />
      </ErrorBoundary>
    );
    expect(screen.getByText(/Something went wrong in Test Tab/)).toBeTruthy();
    expect(screen.getByText("Test crash")).toBeTruthy();
  });

  it("shows Try Again button that resets the error", () => {
    const { rerender } = render(
      <ErrorBoundary>
        <ThrowingChild shouldThrow={true} />
      </ErrorBoundary>
    );
    expect(screen.getByText(/Something went wrong/)).toBeTruthy();

    // Re-render with non-throwing child first, then click Try Again
    rerender(
      <ErrorBoundary>
        <ThrowingChild shouldThrow={false} />
      </ErrorBoundary>
    );
    act(() => {
      fireEvent.click(screen.getByText("Try Again"));
    });
    expect(screen.getByText("Child content")).toBeTruthy();
  });

  it("works without fallbackLabel", () => {
    render(
      <ErrorBoundary>
        <ThrowingChild shouldThrow={true} />
      </ErrorBoundary>
    );
    expect(screen.getByText("Something went wrong")).toBeTruthy();
  });
});
