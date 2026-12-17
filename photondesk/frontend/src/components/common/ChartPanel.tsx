// One frame for every chart: optional title + tools, and one export menu
// (PNG, SVG, Save data CSV). With a title it is a bordered panel with a small
// header; without one it adds only a small export button floating at the
// top-right corner, shown on hover or keyboard focus, so layouts do not change.
// Plotly charts are exported from the graph inside the panel; other charts pass
// `exportPng` (and then have no SVG item).

import { useRef, useState } from "react";
import { Download } from "lucide-react";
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
  /** Classes for the outer element (e.g. a height or width). */
  className?: string;
  children: React.ReactNode;
}

const ITEM = "block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800 cursor-pointer";

function ExportMenu({
  onImage,
  onCsv,
  svg,
  onOpenChange,
}: {
  onImage: (format: "png" | "svg") => void;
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
  const run = (action: () => void) => () => {
    setOpen(false);
    action();
  };
  return (
    <div ref={ref} className="relative" onKeyDown={(e) => { if (e.key === "Escape" && open) { e.stopPropagation(); setOpen(false); } }}>
      <button
        type="button"
        aria-label="Export chart"
        title="Export chart"
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
        className="rounded p-0.5 text-slate-500 hover:text-slate-200 hover:bg-slate-800 cursor-pointer"
      >
        <Download size={13} />
      </button>
      {open && (
        <div role="menu" className="absolute right-0 top-full mt-1 z-50 min-w-[130px] rounded border border-slate-700 bg-slate-900 py-1 shadow-xl">
          <button role="menuitem" type="button" className={ITEM} onClick={run(() => onImage("png"))}>PNG</button>
          {svg && <button role="menuitem" type="button" className={ITEM} onClick={run(() => onImage("svg"))}>SVG</button>}
          {onCsv && <button role="menuitem" type="button" className={ITEM} onClick={run(onCsv)}>Save data CSV</button>}
        </div>
      )}
    </div>
  );
}

export default function ChartPanel({ title, tools, filename, data, exportPng, className = "", children }: ChartPanelProps) {
  const bodyRef = useRef<HTMLDivElement>(null);
  // Every chart follows its own width (e.g. when the sidebar or a side panel
  // closes or opens), titled or not.
  usePlotlyResize(bodyRef);
  const [menuOpen, setMenuOpen] = useState(false);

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
      void Plotly.downloadImage(graph as GraphDiv, {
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
  const menu = <ExportMenu onImage={onImage} onCsv={onCsv} svg={!exportPng} onOpenChange={setMenuOpen} />;

  if (title === undefined) {
    return (
      <div ref={bodyRef} className={`group relative ${className}`}>
        {children}
        <div
          className={`absolute right-1 top-1 z-20 rounded bg-slate-950/70 transition-opacity group-hover:opacity-100 focus-within:opacity-100 ${
            menuOpen ? "opacity-100" : "opacity-0"
          }`}
        >
          {menu}
        </div>
      </div>
    );
  }
  return (
    <section className={`h-full flex flex-col min-h-0 rounded border border-slate-800 bg-slate-900/40 ${className}`}>
      <header className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800">
        <h3 className="text-tiny font-semibold text-slate-200">{title}</h3>
        <div className="ml-auto flex items-center gap-1.5">
          {tools}
          {menu}
        </div>
      </header>
      <div ref={bodyRef} className="flex-1 min-h-0">{children}</div>
    </section>
  );
}
