import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import NewPortfolioMenu from "../NewPortfolioMenu";
import { TEMPLATE_CATALOG } from "@/templates/catalog";

describe("NewPortfolioMenu", () => {
  it("shows blank, library, and duplicate actions when open", () => {
    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        duplicateDisabled={false}
      />,
    );

    expect(screen.getByText("Blank PTS Script")).toBeTruthy();
    expect(screen.getByText("Browse Library")).toBeTruthy();
    expect(screen.getByText("Duplicate Current")).toBeTruthy();
  });

  it("calls the blank callback when blank is selected", () => {
    const onCreateBlank = vi.fn();

    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={onCreateBlank}
        onDuplicateCurrent={vi.fn()}
        duplicateDisabled={false}
      />,
    );

    fireEvent.click(screen.getByText("Blank PTS Script"));

    expect(onCreateBlank).toHaveBeenCalledTimes(1);
  });

  it("dispatches open-template-gallery event and closes when Browse Templates is clicked", () => {
    const onClose = vi.fn();
    const events: CustomEvent[] = [];
    const handler = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:open-template-gallery", handler);

    render(
      <NewPortfolioMenu
        open
        onClose={onClose}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        duplicateDisabled={false}
      />,
    );

    fireEvent.click(screen.getByText("Browse Templates"));

    expect(events.length).toBe(1);
    expect(onClose).toHaveBeenCalledTimes(1);
    window.removeEventListener("photondesk:open-template-gallery", handler);
  });

  it("dispatches switch-sidebar event and closes when Browse Library is clicked", () => {
    const onClose = vi.fn();
    const events: CustomEvent[] = [];
    const handler = (e: Event) => events.push(e as CustomEvent);
    window.addEventListener("photondesk:switch-sidebar", handler);

    render(
      <NewPortfolioMenu
        open
        onClose={onClose}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        duplicateDisabled={false}
      />,
    );

    fireEvent.click(screen.getByText("Browse Library"));

    expect(events.length).toBe(1);
    expect(events[0].detail).toEqual({ mode: "library" });
    expect(onClose).toHaveBeenCalledTimes(1);
    window.removeEventListener("photondesk:switch-sidebar", handler);
  });

  it("disables duplicate current when requested", () => {
    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        duplicateDisabled
      />,
    );

    expect(screen.getByText("Duplicate Current").getAttribute("disabled")).not.toBeNull();
  });

  it("does not show Templates section when onCreateFromTemplate is not provided", () => {
    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
      />,
    );
    expect(screen.queryByText("Templates")).toBeNull();
  });

  it("shows Templates section with catalog entries when onCreateFromTemplate is provided", () => {
    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        onCreateFromTemplate={vi.fn()}
      />,
    );
    expect(screen.getByText("Templates")).toBeTruthy();
    // All templates from the catalog should appear.
    for (const template of TEMPLATE_CATALOG) {
      expect(screen.getByText(template.title)).toBeTruthy();
    }
  });

  it("calls onCreateFromTemplate with the template id and closes when a template is clicked", () => {
    const onCreateFromTemplate = vi.fn();
    const onClose = vi.fn();
    const firstTemplate = TEMPLATE_CATALOG[0];

    render(
      <NewPortfolioMenu
        open
        onClose={onClose}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        onCreateFromTemplate={onCreateFromTemplate}
      />,
    );

    fireEvent.click(screen.getByText(firstTemplate.title));

    expect(onCreateFromTemplate).toHaveBeenCalledTimes(1);
    expect(onCreateFromTemplate).toHaveBeenCalledWith(firstTemplate.id);
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("shows recommended badge for recommended templates", () => {
    const recommended = TEMPLATE_CATALOG.find((t) => t.recommended);
    if (!recommended) return; // skip if catalog has no recommended entry
    render(
      <NewPortfolioMenu
        open
        onClose={vi.fn()}
        onCreateBlank={vi.fn()}
        onDuplicateCurrent={vi.fn()}
        onCreateFromTemplate={vi.fn()}
      />,
    );
    // The RTS script entry and the recommended template both carry the badge.
    expect(screen.getAllByText("recommended")).toHaveLength(2);
  });

  it("opens the new RTS script dialog from its first entry", () => {
    const onClose = vi.fn();
    const opened = vi.fn();
    window.addEventListener("photondesk:new-rts-script", opened);
    render(<NewPortfolioMenu open onClose={onClose} onCreateBlank={vi.fn()} onDuplicateCurrent={vi.fn()} />);
    const first = screen.getAllByRole("button")[0];
    expect(first.textContent).toContain("RTS Script");
    first.click();
    expect(opened).toHaveBeenCalledTimes(1);
    expect(onClose).toHaveBeenCalled();
    window.removeEventListener("photondesk:new-rts-script", opened);
  });
});
