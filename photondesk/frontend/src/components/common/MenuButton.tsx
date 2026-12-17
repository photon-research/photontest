// A button that opens a small menu of actions (Export, More run kinds).
// Escape or a click elsewhere closes it; choosing an item closes it first.

import { useRef, useState, type ReactNode } from "react";
import { ChevronDown } from "lucide-react";
import { useClickOutside } from "@/hooks/useClickOutside";

export interface MenuItem {
  label: ReactNode;
  onSelect: () => void;
  title?: string;
  disabled?: boolean;
  testId?: string;
}

interface Props {
  label: ReactNode;
  items: MenuItem[];
  title?: string;
  disabled?: boolean;
  /** Classes of the opening button. */
  className?: string;
  testId?: string;
  /** Which edge of the button the menu lines up with. */
  align?: "left" | "right";
}

const ITEM = "block w-full px-3 py-1 text-left text-mini text-slate-300 hover:bg-slate-800 cursor-pointer whitespace-nowrap disabled:text-slate-500 disabled:cursor-not-allowed disabled:hover:bg-transparent";

export default function MenuButton({ label, items, title, disabled = false, className = "", testId, align = "right" }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useClickOutside(ref, () => setOpen(false));
  return (
    <div
      ref={ref}
      className="relative inline-flex"
      onKeyDown={(e) => { if (e.key === "Escape" && open) { e.stopPropagation(); setOpen(false); } }}
    >
      <button
        type="button"
        title={title}
        disabled={disabled}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        data-testid={testId}
        className={`inline-flex items-center gap-0.5 ${className}`}
      >
        {label}
        <ChevronDown size={10} aria-hidden="true" />
      </button>
      {open && (
        <div role="menu" className={`absolute top-full mt-1 z-50 min-w-[140px] rounded border border-slate-700 bg-slate-900 py-1 shadow-xl ${align === "right" ? "right-0" : "left-0"}`}>
          {items.map((item, i) => (
            <button
              key={i}
              role="menuitem"
              type="button"
              title={item.title}
              disabled={item.disabled}
              data-testid={item.testId}
              className={ITEM}
              onClick={() => { setOpen(false); item.onSelect(); }}
            >
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
