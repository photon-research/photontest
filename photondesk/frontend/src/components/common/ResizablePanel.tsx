// A left panel with a bar to drag. Its share of the width is remembered per browser.

import { useRef, useState, type KeyboardEvent, type PointerEvent, type ReactNode } from "react";

const MIN = 20;
const MAX = 70;
const STEP = 2;

interface Props {
  storageKey: string;
  /** The share of the width, in percent, before the bar was ever moved. */
  defaultPercent: number;
  /** Beside its neighbour, alone in the whole width, or out of sight (its content stays loaded). */
  mode: "side" | "full" | "hidden";
  label: string;
  children: ReactNode;
}

export default function ResizablePanel({ storageKey, defaultPercent, mode, label, children }: Props) {
  const panelRef = useRef<HTMLDivElement>(null);
  const [percent, setPercent] = useState(() => {
    try {
      const saved = Number(window.localStorage.getItem(storageKey));
      return saved >= MIN && saved <= MAX ? saved : defaultPercent;
    } catch {
      return defaultPercent;
    }
  });
  const resize = (next: number) => {
    const value = Math.min(MAX, Math.max(MIN, Math.round(next * 10) / 10));
    setPercent(value);
    try { window.localStorage.setItem(storageKey, String(value)); } catch { /* kept for this page */ }
  };
  const onPointerMove = (e: PointerEvent<HTMLDivElement>) => {
    const row = panelRef.current?.parentElement?.getBoundingClientRect();
    if (row && e.currentTarget.hasPointerCapture(e.pointerId)) resize(((e.clientX - row.left) / row.width) * 100);
  };
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    e.preventDefault();
    resize(percent + (e.key === "ArrowRight" ? STEP : -STEP));
  };

  return (
    <>
      <div
        ref={panelRef}
        className={mode === "hidden" ? "hidden" : "min-w-0 flex-shrink-0 overflow-hidden"}
        style={{ width: mode === "side" ? `${percent}%` : "100%" }}
      >
        {children}
      </div>
      {mode === "side" && (
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label={label}
          aria-valuenow={Math.round(percent)}
          aria-valuemin={MIN}
          aria-valuemax={MAX}
          tabIndex={0}
          title="Drag to resize"
          onPointerDown={(e) => { e.preventDefault(); e.currentTarget.setPointerCapture(e.pointerId); }}
          onPointerMove={onPointerMove}
          onKeyDown={onKeyDown}
          className="w-1.5 flex-shrink-0 cursor-col-resize touch-none bg-slate-800 transition-colors hover:bg-indigo-500/50 focus-visible:bg-indigo-500 focus-visible:outline-none"
        />
      )}
    </>
  );
}
