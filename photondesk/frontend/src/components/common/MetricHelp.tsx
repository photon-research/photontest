// The label of a number, as a button that shows what the number means. The text
// is drawn in a portal, so a scrolling table or a small card cannot cut it off.

import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

interface Props {
  label: string;
  /** Missing or empty: the label is plain text. */
  description?: string | null;
  className?: string;
}

const EDGE = 8;

export default function MetricHelp({ label, description, className = "" }: Props) {
  const [open, setOpen] = useState(false);
  const buttonRef = useRef<HTMLButtonElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  const tipId = useId();

  // Below the label, or above it when there is no room, and inside the screen.
  useLayoutEffect(() => {
    const tip = tipRef.current;
    if (!open || !buttonRef.current || !tip) return;
    const at = buttonRef.current.getBoundingClientRect();
    const { width, height } = tip.getBoundingClientRect();
    const below = at.bottom + 4;
    const top = below + height > window.innerHeight - EDGE ? at.top - 4 - height : below;
    tip.style.left = `${Math.max(EDGE, Math.min(at.left, window.innerWidth - EDGE - width))}px`;
    tip.style.top = `${Math.max(EDGE, top)}px`;
  }, [open, description]);

  useEffect(() => {
    if (!open) return;
    const close = () => setOpen(false);
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (!buttonRef.current?.contains(target) && !tipRef.current?.contains(target)) close();
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      e.stopPropagation();
      close();
      buttonRef.current?.focus();
    };
    document.addEventListener("mousedown", onMouseDown);
    document.addEventListener("keydown", onKeyDown, true);
    // The text does not move with the page.
    window.addEventListener("scroll", close, true);
    window.addEventListener("resize", close);
    return () => {
      document.removeEventListener("mousedown", onMouseDown);
      document.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("scroll", close, true);
      window.removeEventListener("resize", close);
    };
  }, [open]);

  if (!description) return <span className={className}>{label}</span>;
  return (
    <>
      <button
        ref={buttonRef}
        type="button"
        title={open ? undefined : description}
        aria-expanded={open}
        aria-describedby={open ? tipId : undefined}
        onClick={(e) => { e.stopPropagation(); setOpen((v) => !v); }}
        onBlur={(e) => { if (e.relatedTarget) setOpen(false); }}
        className={`cursor-help text-left hover:underline decoration-dotted underline-offset-2 ${className}`}
      >
        {label}
      </button>
      {open && createPortal(
        <div
          ref={tipRef}
          id={tipId}
          role="tooltip"
          onClick={(e) => e.stopPropagation()}
          className="fixed left-0 top-0 z-50 w-max max-w-[min(280px,calc(100vw-16px))] rounded border border-slate-700 bg-slate-900 px-2 py-1.5 text-mini text-slate-200 shadow-xl"
        >
          {description}
        </div>,
        document.body,
      )}
    </>
  );
}
