import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import TemplateGallery from "../TemplateGallery";
import { TEMPLATE_CATALOG } from "@/templates/catalog";

describe("TemplateGallery", () => {
  it("renders a card for every catalog template", () => {
    render(<TemplateGallery onUseTemplate={vi.fn()} />);
    for (const template of TEMPLATE_CATALOG) {
      expect(screen.getByText(template.title)).toBeTruthy();
    }
  });

  it("shows the recommended badge on the recommended template", () => {
    render(<TemplateGallery onUseTemplate={vi.fn()} />);
    // Exactly one recommended template in the catalog.
    expect(screen.getAllByText(/recommended/i)).toHaveLength(1);
  });

  it("calls onUseTemplate with the template id when Use is clicked", () => {
    const onUseTemplate = vi.fn();
    render(<TemplateGallery onUseTemplate={onUseTemplate} />);

    const rsi = TEMPLATE_CATALOG.find((t) => t.id === "rsi-mean-reversion")!;
    const card = screen.getByText(rsi.title).closest("[data-testid='template-card']");
    expect(card).toBeTruthy();
    const useButton = within(card as HTMLElement).getByRole("button", { name: /use/i });
    fireEvent.click(useButton);

    expect(onUseTemplate).toHaveBeenCalledTimes(1);
    expect(onUseTemplate).toHaveBeenCalledWith("rsi-mean-reversion");
  });

  it("filters templates by a search query against title and tags", () => {
    render(<TemplateGallery onUseTemplate={vi.fn()} />);

    const search = screen.getByPlaceholderText(/search templates/i);
    fireEvent.change(search, { target: { value: "atr" } });

    // The ATR breakout (tag/title match) stays; an unrelated one drops out.
    expect(screen.getByText("Breakout With Trailing Stop")).toBeTruthy();
    expect(screen.queryByText("Momentum Demo")).toBeNull();
  });

  it("shows an empty state when no template matches the query", () => {
    render(<TemplateGallery onUseTemplate={vi.fn()} />);
    const search = screen.getByPlaceholderText(/search templates/i);
    fireEvent.change(search, { target: { value: "zzzznomatch" } });
    expect(screen.getByTestId("empty-state")).toBeTruthy();
  });

  it("surfaces the data source so beginners see which dataset a template uses", () => {
    render(<TemplateGallery onUseTemplate={vi.fn()} />);
    // demo_etf appears for offline-runnable templates.
    expect(screen.getAllByText(/demo_etf/i).length).toBeGreaterThan(0);
  });
});
