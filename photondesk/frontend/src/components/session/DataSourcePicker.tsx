import { useState, useEffect, useRef } from "react";
import { listDatasets, listProviders, previewDataset } from "@/api/data";
import { useClickOutside } from "@/hooks/useClickOutside";
import type { DataFile, DataPreview } from "@/types/data";
import { DATA_PRESETS, resolvePreset } from "@/constants/dataPresets";
import { validateDataSourceInput, isDemoDataSource } from "@/utils/dataSource";
import DataPreviewTable from "@/components/data/DataPreviewTable";

const PREVIEW_ROWS = 10;

interface Props {
  value: string;
  /** Current engine_options — used to detect/label the active universe preset. */
  engineOptions?: Record<string, unknown>;
  /**
   * Apply a data source. Universe presets pass `engineOptions` (e.g.
   * `flexdata_universe`) so the engine resolves them correctly; selecting a
   * plain file/path passes `engineOptions` as `{}` so a previously-selected
   * universe is cleared by the caller.
   */
  onChange: (dataSource: string, engineOptions?: Record<string, unknown>) => void;
}

export default function DataSourcePicker({ value, engineOptions, onChange }: Props) {
  // Which vetted preset (if any) matches the current data_source + engine_options.
  const activePreset = DATA_PRESETS.find((p) => {
    if (p.dataSource !== value) return false;
    if (p.kind === "flexdata_universe") {
      return engineOptions?.flexdata_universe === p.engineOptions.flexdata_universe;
    }
    return true;
  });
  const [open, setOpen] = useState(false);
  const [files, setFiles] = useState<DataFile[]>([]);
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [flexdataAvailable, setFlexdataAvailable] = useState<boolean | null>(null);
  // X19: preview a dataset before committing the selection.
  const [previewPath, setPreviewPath] = useState<string | null>(null);
  const [preview, setPreview] = useState<DataPreview | null>(null);
  const [previewLoading, setPreviewLoading] = useState(false);
  // X19: manual-entry validation error (inline symbol / path).
  const [manualError, setManualError] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const fetchedRef = useRef(false);
  // X30: switch-to-real-data CTA focuses the manual real-data entry.
  const manualInputRef = useRef<HTMLInputElement>(null);

  const togglePreview = (path: string) => {
    setManualError(null);
    if (previewPath === path) {
      setPreviewPath(null);
      setPreview(null);
      return;
    }
    setPreviewPath(path);
    setPreview(null);
    setPreviewLoading(true);
    previewDataset(path, PREVIEW_ROWS)
      .then((p) => setPreview(p))
      .catch(() => setPreview(null))
      .finally(() => setPreviewLoading(false));
  };

  const commitManualEntry = (raw: string) => {
    const result = validateDataSourceInput(raw);
    if (!result.ok) {
      setManualError(result.error ?? "Invalid data source.");
      return;
    }
    setManualError(null);
    onChange(result.value, {});
    setOpen(false);
    setSearch("");
  };

  useEffect(() => {
    if (open && !fetchedRef.current) {
      fetchedRef.current = true;
      setLoading(true);
      setError(null);
      listDatasets()
        .then(setFiles)
        .catch((e) => setError(e?.message ?? "Failed to load datasets"))
        .finally(() => setLoading(false));
      listProviders()
        .then((providers) => {
          setFlexdataAvailable(
            providers.find((provider) => provider.id === "flexdata")?.available === true,
          );
        })
        .catch(() => setFlexdataAvailable(false));
    }
  }, [open]);

  // The catalog is paged on the server (B9): a search queries the server so it
  // covers every file, not only the first page loaded above.
  useEffect(() => {
    if (!open || !search.trim()) return;
    let cancelled = false;
    const timer = setTimeout(() => {
      listDatasets(undefined, false, search.trim())
        .then((found) => { if (!cancelled) setFiles(found); })
        .catch(() => {});
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
  }, [open, search]);

  // Reset transient preview / validation state whenever the popover closes.
  useEffect(() => {
    if (!open) {
      setPreviewPath(null);
      setPreview(null);
      setManualError(null);
    }
  }, [open]);

  useClickOutside(ref, () => setOpen(false));

  const filtered = files.filter((f) => {
    if (!search) return true;
    return (
      f.name.toLowerCase().includes(search.toLowerCase()) ||
      f.path.toLowerCase().includes(search.toLowerCase())
    );
  });

  const displayValue = activePreset
    ? activePreset.label
    : value
      ? (value.split("/").pop() ?? value)
      : "Select data...";

  // X30: the built-in demo dataset is *sample* data — flag it clearly and offer
  // a one-click path to real data so users don't mistake it for live results.
  const isDemo = isDemoDataSource(value);

  return (
    <div className="relative flex items-center gap-1" ref={ref}>
      <button
        onClick={() => setOpen(!open)}
        className={`px-2 py-0.5 text-mini rounded border cursor-pointer truncate max-w-[160px] ${
          value
            ? "bg-slate-800 text-slate-300 border-slate-700 hover:border-indigo-500"
            : "bg-slate-800 text-slate-500 border-slate-700 hover:border-slate-600"
        }`}
        title={value || "No data source selected"}
      >
        {displayValue}
      </button>
      {isDemo && (
        <span
          title="Built-in offline sample dataset — switch to real data for a meaningful backtest"
          className="px-1 py-0.5 text-micro rounded border border-amber-700/60 bg-amber-950/40 text-slate-50 whitespace-nowrap"
        >
          sample data
        </span>
      )}

      {open && (
        <div className="absolute top-full left-0 mt-1 w-72 bg-slate-900 border border-slate-700 rounded-lg shadow-xl z-50 overflow-hidden">
          <div className="p-2 border-b border-slate-800">
            <input
              type="text"
              placeholder="Search datasets..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              autoFocus
              className="w-full bg-slate-800 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 border border-slate-700 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          {/* X30: demo is sample data — nudge toward real data (a vetted preset,
              a catalog file below, or a typed symbol/path) for a real backtest. */}
          {isDemo && (
            <div className="px-2 py-1.5 border-b border-slate-800 bg-amber-950/20 text-mini text-amber-200/90 leading-relaxed">
              <span className="font-mono text-amber-300">demo_etf</span> is built-in
              offline <span className="font-semibold">sample data</span>.
              <button
                type="button"
                onClick={() => manualInputRef.current?.focus()}
                className="ml-1 underline text-amber-200 hover:text-white cursor-pointer"
              >
                Switch to real data
              </button>
              {" "}— pick a universe below, a catalog file, or type a symbol/path.
            </div>
          )}

          <div className="px-2 py-1.5 border-b border-slate-800 bg-slate-950/30 text-micro text-slate-400 leading-relaxed">
            Data quality: Yahoo/current-symbol and ordinary CSV/parquet inputs are not
            point-in-time certified. A validated PIT claim requires a bound sidecar and
            an explicit membership entry gate.
          </div>

          {/* Presets (vetted: map to the engine's accepted data_source + engine_options form) */}
          <div className="px-2 py-1.5 border-b border-slate-800 flex flex-wrap gap-1">
            {DATA_PRESETS.map((preset) => {
              const unavailable = preset.kind === "flexdata_universe" && flexdataAvailable !== true;
              return (
              <button
                key={preset.id}
                disabled={unavailable}
                onClick={() => {
                  if (unavailable) return;
                  const resolved = resolvePreset(preset.id);
                  if (resolved) onChange(resolved.dataSource, resolved.engineOptions);
                  setOpen(false);
                  setSearch("");
                }}
                title={
                  preset.kind === "flexdata_universe"
                    ? `flexdata universe → data_source="${preset.dataSource}", engine_options.flexdata_universe`
                    : preset.dataSource
                }
                className={`px-1.5 py-0.5 rounded text-micro border ${
                  unavailable
                    ? "cursor-not-allowed bg-slate-900 border-slate-800 text-slate-500"
                    : preset.id === activePreset?.id
                      ? "cursor-pointer bg-indigo-500/20 border-indigo-500 text-indigo-300"
                      : "cursor-pointer bg-slate-800 border-slate-700 text-slate-400 hover:border-indigo-500 hover:text-slate-300"
                }`}
              >
                {preset.label}
              </button>
              );
            })}
          </div>
          {flexdataAvailable === false && (
            <div className="px-2 py-1.5 border-b border-slate-800 text-micro text-amber-300/90" role="status">
              FlexData presets need PhotonData in the PhotonDesk backend environment: pip install photondata.
            </div>
          )}

          <div className="max-h-48 overflow-y-auto">
            {loading ? (
              <div className="text-tiny text-slate-500 text-center py-3">Loading...</div>
            ) : error ? (
              <div className="text-tiny text-red-400/70 text-center py-3 px-2">
                {error}
                <button type="button" onClick={() => { fetchedRef.current = false; setError(null); setLoading(true); listDatasets().then(setFiles).catch((e) => setError(e?.message ?? "Failed")).finally(() => setLoading(false)); }} className="block mx-auto mt-1 text-mini text-slate-400 hover:text-slate-200 underline cursor-pointer">Retry</button>
              </div>
            ) : filtered.length === 0 ? (
              <div className="text-tiny text-slate-500 text-center py-3">
                {search ? "No matches" : "No datasets found"}
              </div>
            ) : (
              filtered.map((f) => (
                <div
                  key={f.path}
                  className={`border-b border-slate-800/30 ${
                    f.path === value ? "bg-indigo-500/10" : ""
                  }`}
                >
                  <div className="flex items-stretch">
                    <button
                      onClick={() => {
                        onChange(f.path, {});
                        setOpen(false);
                        setSearch("");
                      }}
                      className="flex-1 min-w-0 text-left px-3 py-1.5 hover:bg-slate-800/70 cursor-pointer"
                    >
                      <div className="text-tiny text-slate-300 truncate">
                        {f.name}
                      </div>
                      <div className="text-mini text-slate-500 flex gap-2">
                        <span className="uppercase">{f.format}</span>
                        <span>{f.size_mb.toFixed(1)} MB</span>
                        {f.rows != null && (
                          <span>{f.rows.toLocaleString()} rows</span>
                        )}
                        {f.date_range && (
                          <span>
                            {f.date_range[0]} - {f.date_range[1]}
                          </span>
                        )}
                      </div>
                    </button>
                    <button
                      type="button"
                      title={previewPath === f.path ? "Hide preview" : "Preview before selecting"}
                      onClick={() => togglePreview(f.path)}
                      className={`px-2 text-mini border-l border-slate-800/50 cursor-pointer ${
                        previewPath === f.path
                          ? "text-indigo-300 bg-indigo-500/10"
                          : "text-slate-500 hover:text-slate-300 hover:bg-slate-800/70"
                      }`}
                    >
                      Preview
                    </button>
                  </div>
                  {previewPath === f.path && (
                    <div className="px-3 pb-2 max-h-40 overflow-auto bg-slate-950/40">
                      {previewLoading ? (
                        <div className="text-mini text-slate-500 py-2">Loading preview…</div>
                      ) : preview ? (
                        <DataPreviewTable preview={preview} />
                      ) : (
                        <div className="text-mini text-slate-500 py-2">No preview available</div>
                      )}
                    </div>
                  )}
                </div>
              ))
            )}
          </div>

          {/* Manual entry — validated before commit (X19). */}
          <div className="p-2 border-t border-slate-800">
            <div className="flex gap-1">
              <input
                ref={manualInputRef}
                type="text"
                placeholder="Or type a path or symbol (e.g. flexdata:AAPL)…"
                defaultValue={value}
                aria-invalid={manualError != null}
                onChange={() => { if (manualError) setManualError(null); }}
                onKeyDown={(e) => {
                  if (e.key === "Enter") {
                    commitManualEntry((e.target as HTMLInputElement).value);
                  }
                }}
                className={`flex-1 bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border focus:outline-none ${
                  manualError ? "border-red-500/70 focus:border-red-500" : "border-slate-700 focus:border-indigo-500"
                }`}
              />
            </div>
            {manualError && (
              <p className="mt-1 text-micro text-red-400/80">{manualError}</p>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
