import { describe, it, expect, vi } from "vitest";
import { render, screen, fireEvent } from "@testing-library/react";
import { Skeleton, SkeletonList, Spinner, EmptyState } from "../Loading";

describe("Skeleton", () => {
  it("renders a shimmer block with aria-hidden and pulse animation", () => {
    render(<Skeleton data-testid="sk" />);
    const el = screen.getByTestId("sk");
    expect(el.getAttribute("aria-hidden")).toBe("true");
    expect(el.className).toContain("animate-pulse");
  });

  it("applies width/height via inline style", () => {
    render(<Skeleton data-testid="sk" width={120} height={8} />);
    const el = screen.getByTestId("sk") as HTMLElement;
    expect(el.style.width).toBe("120px");
    expect(el.style.height).toBe("8px");
  });

  it("merges extra className", () => {
    render(<Skeleton data-testid="sk" className="rounded-full" />);
    expect(screen.getByTestId("sk").className).toContain("rounded-full");
  });
});

describe("SkeletonList", () => {
  it("renders the requested number of placeholder rows", () => {
    render(<SkeletonList rows={4} data-testid="sk-list" />);
    const container = screen.getByTestId("sk-list");
    // Each row is a Skeleton (aria-hidden); the container is a status region.
    expect(container.getAttribute("role")).toBe("status");
    expect(container.querySelectorAll(".animate-pulse").length).toBe(4);
  });

  it("defaults to a sensible row count", () => {
    render(<SkeletonList data-testid="sk-list" />);
    expect(
      screen.getByTestId("sk-list").querySelectorAll(".animate-pulse").length,
    ).toBeGreaterThan(0);
  });
});

describe("Spinner", () => {
  it("renders an accessible status with a default label", () => {
    render(<Spinner />);
    const status = screen.getByRole("status");
    expect(status.getAttribute("aria-label")).toBe("Loading");
    // Visible label hidden via sr-only is not required; aria-label covers it.
    expect(status.querySelector(".animate-spin")).toBeTruthy();
  });

  it("shows a visible label when provided", () => {
    render(<Spinner label="Running backtest" />);
    expect(screen.getByText("Running backtest")).toBeTruthy();
    expect(screen.getByRole("status").getAttribute("aria-label")).toBe(
      "Running backtest",
    );
  });
});

describe("EmptyState", () => {
  it("renders title and description", () => {
    render(<EmptyState title="No runs yet" description="Run a backtest to see it here" />);
    const root = screen.getByTestId("empty-state");
    expect(root).toBeTruthy();
    expect(screen.getByText("No runs yet")).toBeTruthy();
    expect(screen.getByText("Run a backtest to see it here")).toBeTruthy();
  });

  it("renders an action button and fires onClick", () => {
    const onClick = vi.fn();
    render(
      <EmptyState
        title="No directories"
        action={{ label: "Add directory", onClick }}
      />,
    );
    fireEvent.click(screen.getByRole("button", { name: "Add directory" }));
    expect(onClick).toHaveBeenCalledOnce();
  });

  it("works without a description or action", () => {
    render(<EmptyState title="Nothing here" />);
    expect(screen.getByText("Nothing here")).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });
});
