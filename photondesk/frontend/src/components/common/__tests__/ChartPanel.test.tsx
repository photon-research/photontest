import { describe, it, expect, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import { Plotly } from "@/plotly";

vi.mock("@/utils/csv", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/csv")>()),
  downloadCsv: vi.fn(),
}));

import { downloadCsv } from "@/utils/csv";
import ChartPanel from "../ChartPanel";

const downloadImage = vi.fn(() => Promise.resolve(""));
(Plotly as unknown as { downloadImage: typeof downloadImage }).downloadImage = downloadImage;

function renderPanel(props: Partial<React.ComponentProps<typeof ChartPanel>> = {}) {
  return render(
    <ChartPanel
      filename="equity-cumulative"
      data={() => ({ headers: ["date", "A"], rows: [["2020-01-01", 1.5], ["2020-01-02", null]] })}
      {...props}
    >
      <div className="js-plotly-plot" data-testid="graph" />
    </ChartPanel>,
  );
}

const openMenu = () => fireEvent.click(screen.getByRole("button", { name: "Export chart" }));

describe("ChartPanel", () => {
  it("offers PNG, SVG and Save data CSV from one export button", () => {
    renderPanel();
    const button = screen.getByRole("button", { name: "Export chart" });
    expect(button.getAttribute("aria-haspopup")).toBe("menu");
    expect(screen.queryByRole("menu")).toBeNull();
    openMenu();
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual(["PNG", "SVG", "Save data CSV"]);
  });

  it.each(["png", "svg"] as const)("exports the Plotly graph as %s", (format) => {
    renderPanel();
    openMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: format.toUpperCase() }));
    expect(downloadImage).toHaveBeenCalledWith(screen.getByTestId("graph"), {
      format,
      filename: "equity-cumulative",
      width: null,
      height: null,
      setBackground: expect.any(Function),
    });
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("changes the layout of the saved picture only", () => {
    renderPanel({ imageLayout: { showlegend: true } });
    const graph = Object.assign(screen.getByTestId("graph"), { data: [{ name: "Combined" }], layout: { showlegend: false, margin: { t: 5 } } });
    openMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: "PNG" }));
    expect(downloadImage).toHaveBeenCalledWith(
      { data: [{ name: "Combined" }], layout: { showlegend: true, margin: { t: 5 }, width: graph.clientWidth, height: graph.clientHeight } },
      expect.objectContaining({ format: "png" }),
    );
    expect(graph.layout.showlegend).toBe(false);
  });

  it("saves the chart data as CSV with blanks for missing values", () => {
    renderPanel();
    openMenu();
    fireEvent.click(screen.getByRole("menuitem", { name: "Save data CSV" }));
    expect(downloadCsv).toHaveBeenCalledWith("equity-cumulative.csv", ["date", "A"], [["2020-01-01", "1.5"], ["2020-01-02", ""]]);
  });

  it("uses a custom PNG export and hides SVG for non-Plotly charts", () => {
    const exportPng = vi.fn();
    renderPanel({ exportPng, data: undefined });
    openMenu();
    expect(screen.getAllByRole("menuitem").map((m) => m.textContent)).toEqual(["PNG"]);
    fireEvent.click(screen.getByRole("menuitem", { name: "PNG" }));
    expect(exportPng).toHaveBeenCalledWith("equity-cumulative");
    expect(downloadImage).not.toHaveBeenCalled();
  });

  it("renders a titled panel with tools in a small header", () => {
    renderPanel({ title: "Equity", tools: <button type="button">Log</button> });
    expect(screen.getByRole("heading", { name: "Equity" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Log" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Export chart" })).toBeTruthy();
  });

  it("closes the menu on Escape", () => {
    renderPanel();
    openMenu();
    fireEvent.keyDown(screen.getByRole("menu"), { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
  });

  it("resizes an untitled chart when its own width changes (sidebar closes)", () => {
    const observed: Element[] = [];
    const holder: { callback?: () => void } = {};
    const original = globalThis.ResizeObserver;
    globalThis.ResizeObserver = class {
      constructor(cb: () => void) { holder.callback = cb; }
      observe(el: Element) { observed.push(el); }
      disconnect() {}
      unobserve() {}
    } as unknown as typeof ResizeObserver;
    const resize = vi.fn(() => Promise.resolve());
    (Plotly as unknown as { Plots: { resize: typeof resize } }).Plots = { resize };
    const raf = vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => { cb(0); return 1; });
    const rect = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue({ width: 800 } as DOMRect);
    try {
      renderPanel();
      expect(observed).toHaveLength(1);
      resize.mockClear();
      holder.callback?.();
      expect(resize).toHaveBeenCalledWith(screen.getByTestId("graph"));
    } finally {
      globalThis.ResizeObserver = original;
      raf.mockRestore();
      rect.mockRestore();
    }
  });
});

describe("ChartPanel under a finger", () => {
  it.each([undefined, "Title"])("keeps a finger on a Plotly chart for the page (title %s)", (title) => {
    render(
      <ChartPanel title={title} filename="x">
        <div className="js-plotly-plot"><i data-testid="plot" /></div>
        <i data-testid="other" />
      </ChartPanel>,
    );
    const seen = vi.fn();
    for (const id of ["plot", "other"]) screen.getByTestId(id).addEventListener("touchstart", () => seen(id));
    for (const id of ["plot", "other"]) fireEvent.touchStart(screen.getByTestId(id));
    expect(seen.mock.calls).toEqual([["other"]]); // a chart that handles touch itself still gets it
  });
});

describe("ChartPanel enlarge", () => {
  const enlarge = () => fireEvent.click(screen.getByRole("button", { name: "Enlarge chart" }));
  const back = () => screen.getByRole("button", { name: "Back to normal size" });
  const enlarged = () => document.querySelectorAll("[data-enlarged]");
  /** A page with its own Escape (as the Trades tab) around a section with two panels (as the equity block). */
  const page = (onEscape: () => void, className = "") => (
    <div onKeyDown={(e) => { if (e.key === "Escape") onEscape(); }}>
      <section data-testid="block" data-enlarge-root className={className}>
        <ChartPanel filename="one"><div data-testid="one" /></ChartPanel>
        <ChartPanel filename="two" enlarge={false}><div /></ChartPanel>
      </section>
    </div>
  );

  it.each([["titled", "Equity"], ["untitled", undefined]])("grows a %s panel and goes back, without a remount", (_kind, title) => {
    renderPanel({ title });
    const graph = screen.getByTestId("graph");
    enlarge();
    expect(enlarged()).toHaveLength(1);
    expect(enlarged()[0].hasAttribute("data-chart-panel")).toBe(true);
    expect(enlarged()[0].contains(graph)).toBe(true);
    expect(document.activeElement).toBe(enlarged()[0]);
    const button = back();
    fireEvent.click(button);
    expect(enlarged()).toHaveLength(0);
    expect(screen.getByTestId("graph")).toBe(graph);
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Enlarge chart" }));
    expect(document.querySelector("[tabindex]")).toBeNull();
  });

  it("grows the whole section, with one button, and a re-render keeps it", () => {
    const { rerender } = render(page(vi.fn()));
    enlarge();
    rerender(page(vi.fn(), "changed"));
    expect(screen.getByTestId("block").className).toBe("changed");
    expect([...enlarged()]).toEqual([screen.getByTestId("block")]);
  });

  it("closes the menu with the first Escape and goes back with the second; the page sees neither", () => {
    const onEscape = vi.fn();
    render(page(onEscape));
    enlarge();
    fireEvent.click(screen.getAllByRole("button", { name: "Export chart" })[0]);
    // Also when the focus is not in the menu.
    fireEvent.keyDown(screen.getByTestId("block"), { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
    expect(enlarged()).toHaveLength(1);
    fireEvent.keyDown(screen.getByTestId("one"), { key: "Escape" });
    expect(enlarged()).toHaveLength(0);
    expect(onEscape).not.toHaveBeenCalled();
    // Back to normal, Escape is the page's again.
    fireEvent.keyDown(screen.getByTestId("one"), { key: "Escape" });
    expect(onEscape).toHaveBeenCalledTimes(1);
  });

  it("keeps the keys pressed in the open menu from the page", () => {
    const onKey = vi.fn();
    render(<div onKeyDown={onKey}><ChartPanel filename="x"><div /></ChartPanel></div>);
    openMenu();
    fireEvent.keyDown(screen.getByRole("menuitem", { name: "PNG" }), { key: "ArrowDown" });
    expect(onKey).not.toHaveBeenCalled();
    fireEvent.keyDown(screen.getByRole("button", { name: "Export chart" }), { key: "ArrowDown" });
    expect(onKey).toHaveBeenCalledTimes(1);
  });

  it("goes back on Escape after a menu closed with the focus inside it", () => {
    renderPanel();
    enlarge();
    openMenu();
    const item = screen.getByRole("menuitem", { name: "PNG" });
    item.focus();
    fireEvent.keyDown(item, { key: "Escape" });
    expect(screen.queryByRole("menu")).toBeNull();
    fireEvent.keyDown(document.activeElement!, { key: "Escape" });
    expect(enlarged()).toHaveLength(0);
  });

  it("leaves nothing behind when the panel goes while enlarged", () => {
    const onEscape = vi.fn();
    const { rerender } = render(page(onEscape));
    enlarge();
    const block = screen.getByTestId("block");
    rerender(<div onKeyDown={() => onEscape()}><section data-testid="block" data-enlarge-root /></div>);
    expect(screen.getByTestId("block")).toBe(block);
    expect([block.hasAttribute("data-enlarged"), block.hasAttribute("tabindex")]).toEqual([false, false]);
    fireEvent.keyDown(block, { key: "Escape" });
    expect(onEscape).toHaveBeenCalledTimes(1);
  });

  it("scrolls the page back to the chart", () => {
    const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
    render(page(vi.fn()));
    enlarge();
    expect(scroll).not.toHaveBeenCalled();
    fireEvent.click(back());
    expect(scroll.mock.contexts).toEqual([screen.getByTestId("block")]);
    scroll.mockRestore();
  });

  it("exports while enlarged", () => {
    renderPanel();
    enlarge();
    openMenu();
    const png = screen.getByRole("menuitem", { name: "PNG" });
    png.focus();
    fireEvent.click(png);
    expect(downloadImage).toHaveBeenLastCalledWith(screen.getByTestId("graph"), expect.objectContaining({ format: "png" }));
    expect(enlarged()).toHaveLength(1);
    fireEvent.keyDown(document.activeElement!, { key: "Escape" }); // the item is gone, the chart still listens
    expect(enlarged()).toHaveLength(0);
  });
});
