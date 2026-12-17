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
