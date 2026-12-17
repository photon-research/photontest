import { useState, useEffect, useRef } from "react";
import { Settings, ChevronDown, ChevronRight } from "lucide-react";
import { loadEngineOptionsSchema } from "@/api/engineOptions";
import type { EngineOptionField } from "@/types/engineOptions";

const LEGACY_ENGINE_VALUE = "portfolio_deprecated";
// Select value meaning "not set": SessionTab removes the key for "".
const UNSET = "";

interface Props {
  engineOptions: Record<string, unknown>;
  onChange: (key: string, value: unknown) => void;
  /** `dtype` is read only for Python strategies; the adapter drops it otherwise. */
  hasPythonStrategy?: boolean;
}

function resolveValue(opt: EngineOptionField, engineOptions: Record<string, unknown>): unknown {
  const raw = engineOptions[opt.key];
  if (raw !== undefined) return raw;
  return opt.default;
}

function resolveSelectOptions(opt: EngineOptionField, value: unknown): string[] {
  const options = opt.options ?? [];
  if (opt.key === "engine" && value === LEGACY_ENGINE_VALUE && !options.includes(LEGACY_ENGINE_VALUE)) {
    return [LEGACY_ENGINE_VALUE, ...options];
  }
  // Options without a schema default stay unset until the user picks a value.
  if (opt.default == null) return [UNSET, ...options];
  return options;
}

function optionLabel(opt: EngineOptionField, value: string): string {
  if (opt.key === "engine" && value === LEGACY_ENGINE_VALUE) {
    return "portfolio_deprecated (legacy saved value)";
  }
  if (value === UNSET) return "default";
  return value;
}

function OptionControl({ opt, value, onChange }: { opt: EngineOptionField; value: unknown; onChange: (v: unknown) => void }) {
  switch (opt.control) {
    case "select": {
      const selectOptions = resolveSelectOptions(opt, value);
      return (
        <select
          value={String(value ?? UNSET)}
          onChange={(e) => onChange(e.target.value)}
          aria-label={opt.key}
          className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300 focus:border-indigo-500 focus:outline-none"
        >
          {selectOptions.map((o) => (
            <option key={o} value={o}>{optionLabel(opt, o)}</option>
          ))}
        </select>
      );
    }
    case "toggle":
      return (
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          aria-label={opt.description || opt.key}
          className="accent-indigo-500"
        />
      );
    case "number":
      return (
        <input
          type="number"
          value={value != null ? String(value) : ""}
          onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))}
          placeholder="auto"
          aria-label={opt.key}
          className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300 w-16 focus:border-indigo-500 focus:outline-none"
        />
      );
    case "json":
      return (
        <textarea
          value={typeof value === "string" ? value : value ? JSON.stringify(value) : ""}
          onChange={(e) => {
            try { onChange(JSON.parse(e.target.value)); } catch { onChange(e.target.value); }
          }}
          placeholder="JSON"
          rows={2}
          aria-label={opt.key}
          className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300 w-full font-mono focus:border-indigo-500 focus:outline-none"
        />
      );
    default:
      return (
        <input
          type="text"
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value || undefined)}
          aria-label={opt.key}
          className="bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300 w-full focus:border-indigo-500 focus:outline-none"
        />
      );
  }
}

function OptionRow({ opt, engineOptions, onChange }: { opt: EngineOptionField; engineOptions: Record<string, unknown>; onChange: (key: string, v: unknown) => void }) {
  const value = resolveValue(opt, engineOptions);
  return (
    <div className="flex items-center justify-between gap-2 py-0.5">
      <div className="flex-1 min-w-0">
        <div className="text-mini text-slate-300 truncate">{opt.key}</div>
        <div className="text-micro text-slate-500 truncate" title={opt.description}>{opt.description}</div>
      </div>
      <div className="flex-shrink-0">
        <OptionControl opt={opt} value={value} onChange={(v) => onChange(opt.key, v)} />
      </div>
    </div>
  );
}

function matches(opt: EngineOptionField, query: string): boolean {
  return opt.key.toLowerCase().includes(query) || opt.description.toLowerCase().includes(query);
}

export default function EngineOptionsPopover({ engineOptions, onChange, hasPythonStrategy = false }: Props) {
  const [open, setOpen] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [schema, setSchema] = useState<EngineOptionField[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [query, setQuery] = useState("");
  const popoverRef = useRef<HTMLDivElement>(null);

  // Load the engine's option schema the first time the popover opens (cached per page).
  useEffect(() => {
    if (!open || schema) return;
    let active = true;
    setFailed(false);
    loadEngineOptionsSchema().then(
      (fields) => { if (active) setSchema(fields); },
      () => { if (active) setFailed(true); },
    );
    return () => { active = false; };
  }, [open, schema]);

  // Close on Escape
  useEffect(() => {
    if (!open) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(false);
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [open]);

  // Close on outside click
  useEffect(() => {
    if (!open) return;
    const handler = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open]);

  const q = query.trim().toLowerCase();
  const visible = (schema ?? []).filter(
    (opt) => (hasPythonStrategy || opt.key !== "dtype") && (!q || matches(opt, q)),
  );
  const common = visible.filter((opt) => opt.section === "common");
  const advanced = visible.filter((opt) => opt.section === "advanced");
  // A search shows its Advanced matches without needing the section opened.
  const showAdvanced = advancedOpen || q !== "";

  return (
    <div className="relative" ref={popoverRef}>
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-label="Engine options"
        className="inline-flex items-center px-2 py-1 text-mini text-slate-400 hover:text-slate-200 bg-slate-800 border border-slate-700 rounded cursor-pointer"
      >
        <Settings size={12} aria-hidden="true" />
      </button>
      {open && (
        <div className="absolute right-0 top-full mt-1 w-96 bg-slate-900 border border-slate-700 rounded-lg shadow-xl z-50 max-h-[70vh] overflow-y-auto">
          {!schema ? (
            <div className="px-3 py-2 text-mini text-slate-500">
              {failed ? "Engine options unavailable" : "Loading options…"}
            </div>
          ) : (
            <>
              <div className="sticky top-0 bg-slate-900 px-3 pt-2 pb-1.5 border-b border-slate-800">
                <input
                  type="search"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Search options"
                  aria-label="Search engine options"
                  className="w-full bg-slate-800 border border-slate-700 rounded px-1.5 py-0.5 text-mini text-slate-300 focus:border-indigo-500 focus:outline-none"
                />
              </div>
              {/* Common section */}
              {common.length > 0 && (
                <div className="px-3 py-1.5 border-b border-slate-800">
                  <div className="text-tiny font-semibold text-slate-300 mb-1">Common</div>
                  {common.map((opt) => (
                    <OptionRow key={opt.key} opt={opt} engineOptions={engineOptions} onChange={onChange} />
                  ))}
                </div>
              )}
              {/* Advanced section */}
              {advanced.length > 0 && (
                <div className="px-3 py-1.5">
                  <button
                    type="button"
                    onClick={() => setAdvancedOpen(!advancedOpen)}
                    aria-expanded={showAdvanced}
                    className="text-tiny font-semibold text-slate-300 mb-1 cursor-pointer flex items-center gap-1"
                  >
                    <span className="inline-flex" aria-hidden="true">
                      {showAdvanced ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                    </span>
                    Advanced
                    <span className="font-normal text-slate-500">({advanced.length})</span>
                  </button>
                  {showAdvanced && advanced.map((opt) => (
                    <OptionRow key={opt.key} opt={opt} engineOptions={engineOptions} onChange={onChange} />
                  ))}
                </div>
              )}
              {visible.length === 0 && (
                <div className="px-3 py-2 text-mini text-slate-500">No matching options</div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
