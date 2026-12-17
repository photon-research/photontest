import { describe, it, expect } from "vitest";
import { render, screen } from "@testing-library/react";
import SourceStatusBadge from "../SourceStatusBadge";

describe("SourceStatusBadge", () => {
  it("shows 'Source synced' when synced", () => {
    render(<SourceStatusBadge status="synced" />);
    expect(screen.getByText("Source synced")).toBeTruthy();
  });

  it("shows 'Saving...' when saving", () => {
    render(<SourceStatusBadge status="saving" />);
    expect(screen.getByText("Saving...")).toBeTruthy();
  });

  it("shows 'Source invalid' when invalid", () => {
    render(<SourceStatusBadge status="invalid" />);
    expect(screen.getByText("Source invalid")).toBeTruthy();
  });

  it("renders 'Saved' for saved status", () => {
    render(<SourceStatusBadge status="saved" />);
    expect(screen.getByText("Saved")).toBeTruthy();
  });

  it("applies emerald color for synced", () => {
    render(<SourceStatusBadge status="synced" />);
    expect(screen.getByTestId("source-status-badge").className).toContain("emerald");
  });

  it("applies amber color for invalid", () => {
    render(<SourceStatusBadge status="invalid" />);
    expect(screen.getByTestId("source-status-badge").className).toContain("amber");
  });
});
