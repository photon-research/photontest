// One accessible tab strip (role=tablist/tab, roving focus with Left/Right,
// Home/End) for the sub-tabs of results, analysis and the data explorer.
// When the tabs do not fit, the strip scrolls sideways and keeps the chosen tab in view.

import { useEffect, useRef, type KeyboardEvent, type ReactNode } from "react";

interface Props<T extends string> {
  tabs: readonly T[];
  value: T;
  onChange: (tab: T) => void;
  ariaLabel: string;
  label?: (tab: T) => ReactNode;
  /** id prefix: tab `${idPrefix}-tab-${tab}`, panel `${idPrefix}-panel`. */
  idPrefix?: string;
  className?: string;
  size?: "tiny" | "mini";
}

export const tabPanelId = (idPrefix: string) => `${idPrefix}-panel`;
export const tabId = (idPrefix: string, tab: string) => `${idPrefix}-tab-${tab}`;

export default function TabBar<T extends string>({
  tabs,
  value,
  onChange,
  ariaLabel,
  label = (tab) => tab,
  idPrefix,
  className = "",
  size = "tiny",
}: Props<T>) {
  const refs = useRef<(HTMLButtonElement | null)[]>([]);
  const selectedIndex = tabs.indexOf(value);

  useEffect(() => {
    refs.current[selectedIndex]?.scrollIntoView?.({ block: "nearest", inline: "nearest" });
  }, [selectedIndex]);

  const move = (event: KeyboardEvent<HTMLButtonElement>, index: number) => {
    let next = -1;
    if (event.key === "ArrowRight") next = (index + 1) % tabs.length;
    else if (event.key === "ArrowLeft") next = (index - 1 + tabs.length) % tabs.length;
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = tabs.length - 1;
    if (next < 0) return;
    event.preventDefault();
    onChange(tabs[next]);
    refs.current[next]?.focus();
  };

  return (
    <div role="tablist" aria-label={ariaLabel} className={`flex items-center gap-0 min-w-0 overflow-x-auto overflow-y-hidden ${className}`}>
      {tabs.map((tab, index) => {
        const selected = tab === value;
        return (
          <button
            key={tab}
            ref={(el) => { refs.current[index] = el; }}
            type="button"
            role="tab"
            id={idPrefix ? tabId(idPrefix, tab) : undefined}
            aria-selected={selected}
            aria-controls={idPrefix && selected ? tabPanelId(idPrefix) : undefined}
            tabIndex={selected ? 0 : -1}
            onClick={() => onChange(tab)}
            onKeyDown={(e) => move(e, index)}
            className={`flex-shrink-0 whitespace-nowrap px-3 ${size === "tiny" ? "py-1.5 text-tiny" : "py-1 text-mini"} font-medium transition-colors cursor-pointer border-b-2 -mb-px ${
              selected ? "text-slate-200 border-indigo-500" : "text-slate-500 border-transparent hover:text-slate-300"
            }`}
          >
            {label(tab)}
          </button>
        );
      })}
    </div>
  );
}
