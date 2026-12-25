// One frame for every chart: optional title + tools, an Enlarge button and one
// export menu (PNG, SVG, Save data CSV). With a title it is a bordered panel
// with a small header; without one it adds only the small buttons floating at
// the top-right corner, shown on hover or keyboard focus, so layouts do not
// change. Touch screens have no hover: there they stay visible, above the chart.
// Plotly charts are exported from the graph inside the panel; other charts pass
// `exportPng` (and then have no SVG item).

import { useEffect, useRef, useState } from "react";
import { Download, Maximize2, Minimize2 } from "lucide-react";
import { Plotly } from "@/plotly";
import { usePlotlyResize } from "@/hooks/usePlotlyResize";
import { useClickOutside } from "@/hooks/useClickOutside";
import { downloadCsv } from "@/utils/csv";
import { tableToCsvRows, type ChartTable } from "@/utils/chartData";

type GraphDiv = Parameters<typeof Plotly.downloadImage>[0];

export interface ChartPanelProps {
  title?: React.ReactNode;
  tools?: React.ReactNode;
  /** Base file name without extension, e.g. "equity-cumulative". */
  filename: string;
  /** The chart's full data as a table, read when "Save data CSV" is chosen. */
  data?: () => ChartTable;
  /** PNG export for non-Plotly charts (gets `filename`); hides the SVG item. */
  exportPng?: (filename: string) => void;
  /** False where the panel shows a table: there is no picture to save. */
  picture?: boolean;
  /** Layout changes for the saved picture only, e.g. a legend the screen shows outside the chart. */
  imageLayout?: Record<string, unknown>;
  /** False hides the Enlarge button, for a panel that grows with its neighbour. */
  enlarge?: boolean;
  /** Classes for the outer element (e.g. a height or width). */
  className?: string;
  children: React.ReactNode;
}

const BUTTON = "flex items-center justify-center rounded p-0.5 text-slate-500 hover:text-slate-200 hover:bg-slate-800 cursor-pointer pointer-coarse:size-10";
const ITEM = "block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800 cursor-pointer";

function ExportMenu({
  onImage,
  onCsv,
  svg,
  onOpenChange,
}: {
  onImage?: (format: "png" | "svg") => void;
  onCsv?: () => void;
  svg: boolean;
  onOpenChange?: (open: boolean) => void;
}) {
  const [open, setOpenState] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const setOpen = (value: boolean) => {
    setOpenState(value);
    onOpenChange?.(value);
  };
  useClickOutside(ref, () => { if (open) setOpen(false); });
  // The menu's items go away with it, and the focus with them: an enlarged chart
  // keeps it, so Escape still brings the chart back.
  const keepFocus = () => ref.current?.closest<HTMLElement>("[data-enlarged]")?.focus({ preventScroll: true });
  // The open menu takes Escape first, wherever the focus is, before an enlarged
  // chart or the page around it.
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      keepFocus();
      setOpenState(false);
      onOpenChange?.(false);
    };
    document.addEventListener("keydown", onKeyDown, true);
    return () => document.removeEventListener("keydown", onKeyDown, true);
  }, [open, onOpenChange]);
  const run = (action: () => void) => () => {
    setOpen(false);
    keepFocus();
    action();
  };
  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        aria-label="Export chart"
        title="Export chart"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className={BUTTON}
      >
        <Download size={13} />
      </button>
      {open && (
        // Keys pressed in the open menu are the menu's: an arrow must not pick
        // another trade under it (Escape is taken above, before this).
        <div role="menu" onKeyDown={(e) => e.stopPropagation()} className="absolute right-0 top-full mt-1 z-50 min-w-[130px] rounded border border-slate-700 bg-slate-900 py-1 shadow-xl">
          {onImage && <button role="menuitem" type="button" className={ITEM} onClick={run(() => onImage("png"))}>PNG</button>}
          {onImage && svg && <button role="menuitem" type="button" className={ITEM} onClick={run(() => onImage("svg"))}>SVG</button>}
          {onCsv && <button role="menuitem" type="button" className={ITEM} onClick={run(onCsv)}>Save data CSV</button>}
        </div>
      )}
    </div>
  );
}

/**
 * The button that lets a chart fill the window, and go back. The chart's section
 * (`data-enlarge-root`), or else the panel, gets the attribute `data-enlarged`;
 * index.css does the rest, so nothing is drawn anew and the zoom stays.
 */
function EnlargeButton({ enlarged, onChange }: { enlarged: boolean; onChange: (enlarged: boolean) => void }) {
  const ref = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const button = ref.current;
    const root = button?.closest<HTMLElement>("[data-enlarge-root]") ?? button?.closest<HTMLElement>("[data-chart-panel]");
    if (!enlarged || !button || !root) return;
    // The page under it must not see this Escape (Trades closes its chart on it).
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      onChange(false);
    };
    root.setAttribute("data-enlarged", "");
    root.tabIndex = -1;
    root.focus({ preventScroll: true });
    root.addEventListener("keydown", onKeyDown);
    return () => {
      root.removeEventListener("keydown", onKeyDown);
      root.removeAttribute("data-enlarged");
      root.removeAttribute("tabindex");
      root.scrollIntoView({ block: "nearest" });
      button.focus({ preventScroll: true });
    };
  }, [enlarged, onChange]);
  const label = enlarged ? "Back to normal size" : "Enlarge chart";
  const Icon = enlarged ? Minimize2 : Maximize2;
  return (
    <button ref={ref} type="button" aria-label={label} title={enlarged ? `${label} (Esc)` : label} onClick={() => onChange(!enlarged)} className={BUTTON}>
      <Icon size={13} />
    </button>
  );
}

/**
 * Plotly takes every touch on a chart, so on a page full of charts a finger
 * could not scroll. Kept from it, a swipe scrolls the page and a tap arrives
 * once, as the browser's click.
 */
function keepTouchForPage(e: React.TouchEvent) {
  if ((e.target as Element).closest(".js-plotly-plot")) e.stopPropagation();
}

export default function ChartPanel({ title, tools, filename, data, exportPng, picture = true, imageLayout, enlarge = true, className = "", children }: ChartPanelProps) {
  const bodyRef = useRef<HTMLDivElement>(null);
  // Every chart follows its own width (e.g. when the sidebar or a side panel
  // closes or opens), titled or not.
  usePlotlyResize(bodyRef);
  const [menuOpen, setMenuOpen] = useState(false);
  const [enlarged, setEnlarged] = useState(false);

  const onImage = (format: "png" | "svg") => {
    if (exportPng && format === "png") {
      exportPng(filename);
      return;
    }
    const graph = bodyRef.current?.querySelector(".js-plotly-plot");
    if (graph) {
      // Charts draw on a transparent canvas; the image gets the app's surface so
      // its light text stays readable outside the app.
      const surface = getComputedStyle(document.documentElement).getPropertyValue("--color-slate-950").trim() || "#0d0d1a";
      const setBackground = (gd: { _fullLayout?: { _paper?: { style: (k: string, v: string) => void } } }) => {
        gd._fullLayout?._paper?.style("background", surface);
      };
      const { data: traces, layout } = graph as unknown as { data: unknown[]; layout: Record<string, unknown> };
      const picture = imageLayout
        ? { data: traces, layout: { ...layout, ...imageLayout, width: graph.clientWidth, height: graph.clientHeight } }
        : graph;
      void Plotly.downloadImage(picture as unknown as GraphDiv, {
        format,
        filename,
        width: null,
        height: null,
        setBackground,
      } as unknown as Parameters<typeof Plotly.downloadImage>[1]);
    }
  };
  const onCsv = data
    ? () => {
        const table = data();
        downloadCsv(`${filename}.csv`, table.headers, tableToCsvRows(table));
      }
    : undefined;
  const buttons = (
    <>
      {enlarge && <EnlargeButton enlarged={enlarged} onChange={setEnlarged} />}
      <ExportMenu onImage={picture ? onImage : undefined} onCsv={onCsv} svg={!exportPng} onOpenChange={setMenuOpen} />
    </>
  );

  if (title === undefined) {
    return (
      <div ref={bodyRef} data-chart-panel onTouchStartCapture={keepTouchForPage} className={`group relative pointer-coarse:pt-10 ${enlarged ? "pt-6" : ""} ${className}`}>
        {children}
        <div
          className={`absolute right-1 top-1 z-20 flex items-center gap-1 rounded bg-slate-950/70 transition-opacity group-hover:opacity-100 focus-within:opacity-100 pointer-coarse:top-0 pointer-coarse:opacity-100 ${
            menuOpen || enlarged ? "opacity-100" : "opacity-0"
          }`}
        >
          {buttons}
        </div>
      </div>
    );
  }
  return (
    <section data-chart-panel className={`h-full flex flex-col min-h-0 rounded border border-slate-800 bg-slate-900/40 ${className}`}>
      <header className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800">
        <h3 className="text-tiny font-semibold text-slate-200">{title}</h3>
        <div className="ml-auto flex items-center gap-1.5">
          {tools}
          {buttons}
        </div>
      </header>
      <div ref={bodyRef} onTouchStartCapture={keepTouchForPage} className="flex-1 min-h-0">{children}</div>
    </section>
  );
}
