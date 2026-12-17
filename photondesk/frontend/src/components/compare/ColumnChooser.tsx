// Column chooser over the engine metric registry, grouped, with presets.

import { useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import { useClickOutside } from "@/hooks/useClickOutside";
import { COLUMN_PRESETS, metricMeta, type ResolvedRegistry } from "@/utils/metricRegistry";

interface Props {
  registry: ResolvedRegistry;
  /** Metric keys present in the loaded runs (engine output), shown even when unregistered. */
  availableKeys: string[];
  columns: string[];
  onChange: (columns: string[]) => void;
}

export default function ColumnChooser({ registry, availableKeys, columns, onChange }: Props) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useClickOutside(ref, () => setOpen(false));

  const registered = new Set(registry.metrics.map((m) => m.key));
  const extra = availableKeys.filter((k) => !registered.has(k)).sort();
  const groups = [
    ...registry.groups.map((group) => ({ group, keys: registry.metrics.filter((m) => m.group === group).map((m) => m.key) })),
    ...(extra.length > 0 ? [{ group: "Other", keys: extra }] : []),
  ].filter((g) => g.keys.length > 0);

  const toggle = (key: string) =>
    onChange(columns.includes(key) ? columns.filter((k) => k !== key) : [...columns, key]);

  return (
    <div ref={ref} className="relative">
      <button
        type="button"
        aria-haspopup="dialog"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
        className="inline-flex items-center gap-1 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-mini font-medium text-slate-300 hover:text-white cursor-pointer"
      >
        Columns <ChevronDown size={11} />
      </button>
      {open && (
        <div
          role="dialog"
          aria-label="Choose columns"
          className="absolute right-0 top-full mt-1 z-50 w-[420px] max-h-[460px] overflow-y-auto rounded border border-slate-700 bg-slate-900 p-2 shadow-xl"
        >
          <div className="flex flex-wrap items-center gap-1 pb-2 mb-2 border-b border-slate-800">
            <span className="text-micro uppercase tracking-wider text-slate-500 mr-1">Presets</span>
            {Object.entries(COLUMN_PRESETS).map(([name, keys]) => (
              <button
                key={name}
                type="button"
                onClick={() => onChange(keys)}
                className="rounded border border-slate-700 px-1.5 py-0.5 text-mini text-slate-300 hover:border-indigo-500/70 hover:text-white cursor-pointer"
              >
                {name}
              </button>
            ))}
          </div>
          <div className="grid grid-cols-2 gap-x-3 gap-y-2">
            {groups.map(({ group, keys }) => (
              <fieldset key={group}>
                <legend className="text-micro uppercase tracking-wider text-slate-500 mb-0.5">{group}</legend>
                {keys.map((key) => {
                  const meta = metricMeta(registry, key);
                  return (
                    <label key={key} title={meta.description} className="flex items-center gap-1.5 py-px text-mini text-slate-300 cursor-pointer hover:text-white">
                      <input type="checkbox" checked={columns.includes(key)} onChange={() => toggle(key)} />
                      {meta.label}
                    </label>
                  );
                })}
              </fieldset>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
