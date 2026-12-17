import { useRef } from "react";
import { useClickOutside } from "@/hooks/useClickOutside";

export interface MenuItem {
  label: string;
  onClick: () => void;
  danger?: boolean;
  disabled?: boolean;
  separatorAbove?: boolean;
}

interface Props {
  x: number;
  y: number;
  items: MenuItem[];
  onClose: () => void;
}

export default function ContextMenu({ x, y, items, onClose }: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useClickOutside(ref, onClose);
  return (
    <div
      ref={ref}
      role="menu"
      data-testid="context-menu"
      className="fixed z-50 bg-slate-800 border border-slate-700 rounded shadow-lg py-1 min-w-[140px]"
      style={{ left: x, top: y }}
    >
      {items.map((item) => (
        <div key={item.label}>
          {item.separatorAbove && (
            <div className="mx-2 my-1 border-t border-slate-700" />
          )}
          <button
            onClick={() => {
              if (item.disabled) {
                return;
              }
              item.onClick();
              onClose();
            }}
            disabled={item.disabled}
            className={`w-full text-left px-3 py-1.5 text-tiny ${
              item.disabled
                ? "cursor-not-allowed text-slate-500"
                : `cursor-pointer hover:bg-slate-700 ${
                  item.danger ? "text-red-400 hover:text-red-300" : "text-slate-300"
                }`
            }`}
          >
            {item.label}
          </button>
        </div>
      ))}
    </div>
  );
}
