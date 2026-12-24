import { useState, useEffect, useCallback, useMemo } from "react";
import { Folder, CornerLeftUp } from "lucide-react";
import { listProviders, listSymbols, previewDataset, checkDataQuality, type QualityReport } from "@/api/data";
import type { CatalogSort, DataFile, DataPreview, DataProvider, DataSymbols } from "@/types/data";
import { useTableKeyboardNav } from "@/hooks/useTableKeyboardNav";
import DataPreviewTable from "./DataPreviewTable";
import DataQualityPanel from "./DataQualityPanel";
import GetPrices from "./GetPrices";
import { useCatalogBrowser } from "./useCatalogBrowser";
import TabBar from "@/components/common/TabBar";
import { setDefaultData } from "@/api/settings";
import { NEW_RTS_EVENT, type NewRtsRequest } from "@/templates/rtsTemplate";
import { errorText } from "@/utils/libraryFiles";

const DETAIL_TABS = ["info", "preview", "quality"] as const;

type DetailTab = "info" | "preview" | "quality";
type SortKey = CatalogSort;

const LOCAL_PROVIDER = "local";

const SORT_OPTIONS: { value: SortKey; label: string }[] = [
  { value: "name", label: "Name" },
  { value: "size", label: "Size" },
  { value: "rows", label: "Rows" },
  { value: "modified", label: "Modified" },
];

export default function DataExplorerTab() {
  const [selected, setSelected] = useState<DataFile | null>(null);
  const [detailTab, setDetailTab] = useState<DetailTab>("info");

  // Providers + active provider tab
  const [providers, setProviders] = useState<DataProvider[]>([]);
  const [activeProvider, setActiveProvider] = useState<string>(LOCAL_PROVIDER);

  // X19 + B9: server-side filter / sort / rescan, one folder (or page) at a time.
  const [sortKey, setSortKey] = useState<SortKey>("name");
  const catalog = useCatalogBrowser({ provider: activeProvider, sort: sortKey });
  const { files, total, dirs, loading, rescanning } = catalog;
  const filter = catalog.query;

  // L9: provider symbol enumeration (when the backing library is installed).
  const [symbols, setSymbols] = useState<DataSymbols | null>(null);
  const [symbolsLoading, setSymbolsLoading] = useState(false);
  const [symbolFilter, setSymbolFilter] = useState("");
  const [symbolMarket, setSymbolMarket] = useState("");

  // Cached data per path
  const [previewCache, setPreviewCache] = useState<Record<string, DataPreview>>({});
  const [qualityCache, setQualityCache] = useState<Record<string, QualityReport | string>>({}); // a string says why there is none
  const [previewLoading, setPreviewLoading] = useState(false);
  const [qualityLoading, setQualityLoading] = useState(false);

  useEffect(() => {
    listProviders()
      .then(setProviders)
      .catch(() => {});
  }, []);

  useEffect(() => {
    setSelected(null);
  }, [activeProvider]);

  const activeProviderInfo = providers.find((p) => p.id === activeProvider);
  const isSymbolEnumerable = activeProviderInfo?.symbol_enumerable ?? false;

  // L9: enumerate the provider's symbols when its library is installed. Re-runs
  // on provider/market change. Filtering is client-side over the listing.
  useEffect(() => {
    if (!isSymbolEnumerable) {
      setSymbols(null);
      return;
    }
    let cancelled = false;
    setSymbolsLoading(true);
    listSymbols(activeProvider, symbolMarket ? { market: symbolMarket } : {})
      .then((s) => {
        if (!cancelled) setSymbols(s);
      })
      .catch(() => {
        if (!cancelled) setSymbols(null);
      })
      .finally(() => {
        if (!cancelled) setSymbolsLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [isSymbolEnumerable, activeProvider, symbolMarket]);

  // Reset symbol-browse transient state when switching providers.
  useEffect(() => {
    setSymbolFilter("");
    setSymbolMarket("");
  }, [activeProvider]);

  // L9: client-side substring filter over the enumerated symbols.
  const visibleSymbols = useMemo(() => {
    const all = symbols?.symbols ?? [];
    const q = symbolFilter.trim().toLowerCase();
    return q ? all.filter((s) => s.toLowerCase().includes(q)) : all;
  }, [symbols, symbolFilter]);

  // L9: picking a symbol sets the active session's data source as `prefix:SYMBOL`.
  const handlePickSymbol = useCallback(
    (sym: string) => {
      const prefix = activeProviderInfo?.data_source_prefix ?? `${activeProvider}:`;
      window.dispatchEvent(
        new CustomEvent("photondesk:set-data-source", {
          detail: { dataSource: `${prefix}${sym}` },
        }),
      );
    },
    [activeProvider, activeProviderInfo],
  );

  // X19: force a fresh disk scan (picks up files added since the last scan).
  const handleRescan = catalog.rescan;

  // B9: the server already filtered, sorted and paged the listing.
  const visibleFiles = files;

  const handleSelectFile = useCallback((f: DataFile) => {
    setSelected(f);
    setDetailTab("info");
  }, []);

  // L7: keyboard navigation of the dataset list (j/k/arrows + Enter), mirroring
  // the recent-runs / sweep tables. Enter selects the active row.
  const activateFile = useCallback(
    (i: number) => {
      const f = visibleFiles[i];
      if (f) handleSelectFile(f);
    },
    [visibleFiles, handleSelectFile],
  );
  const { activeIndex, setActiveIndex, handleKeyDown } = useTableKeyboardNav(
    visibleFiles.length,
    activateFile,
  );

  // X19: Data Explorer -> session. "Send to active" reuses the unscoped
  // set-data-source event (mirrors SidebarPanel); "Use in new" asks AppShell to
  // spin up a fresh session seeded with this data source.
  const handleSendToActive = useCallback((f: DataFile) => {
    window.dispatchEvent(
      new CustomEvent("photondesk:set-data-source", { detail: { dataSource: f.path } }),
    );
  }, []);

  // A new RTS script that reads this file (Settings: DataFile).
  const handleUseInNew = useCallback((f: DataFile) => {
    window.dispatchEvent(
      new CustomEvent<NewRtsRequest>(NEW_RTS_EVENT, { detail: { dataFile: f.path, name: f.name } }),
    );
  }, []);

  // RTS scripts without their own data run on this file.
  const [defaultNote, setDefaultNote] = useState<{ path: string; text: string; ok: boolean } | null>(null);
  const handleSetDefault = useCallback(async (f: DataFile) => {
    try {
      await setDefaultData(f.path);
      setDefaultNote({ path: f.path, ok: true, text: "Default data for RTS scripts without their own data." });
    } catch (e) {
      setDefaultNote({ path: f.path, ok: false, text: errorText(e) });
    }
  }, []);

  const handleTabChange = useCallback(
    (tab: DetailTab) => {
      setDetailTab(tab);
      if (!selected) return;
      const path = selected.path;

      if (tab === "preview" && !previewCache[path]) {
        setPreviewLoading(true);
        previewDataset(path, 20)
          .then((p) => setPreviewCache((c) => ({ ...c, [path]: p })))
          .catch(() => {})
          .finally(() => setPreviewLoading(false));
      }

      if (tab === "quality" && !qualityCache[path]) {
        setQualityLoading(true);
        checkDataQuality(path)
          .catch(errorText)
          .then((q) => setQualityCache((c) => ({ ...c, [path]: q })))
          .finally(() => setQualityLoading(false));
      }
    },
    [selected, previewCache, qualityCache],
  );

  const isBrowsable = activeProviderInfo?.browsable ?? activeProvider === LOCAL_PROVIDER;

  return (
    <div className="h-full flex bg-slate-950">
      {/* File list */}
      <div className="w-64 border-r border-slate-800 flex flex-col overflow-hidden">
        {/* Provider tabs */}
        {providers.length > 1 && (
          <div className="flex flex-wrap gap-1 px-2 py-1.5 border-b border-slate-800 flex-shrink-0">
            {providers.map((p) => (
              <button
                key={p.id}
                onClick={() => setActiveProvider(p.id)}
                title={p.hint}
                className={`px-1.5 py-0.5 rounded text-micro border cursor-pointer ${
                  p.id === activeProvider
                    ? "bg-indigo-500/20 border-indigo-500 text-indigo-300"
                    : "bg-slate-800 border-slate-700 text-slate-400 hover:border-indigo-500 hover:text-slate-300"
                } ${!p.available ? "opacity-60" : ""}`}
              >
                {p.label}
              </button>
            ))}
          </div>
        )}
        <div className="px-3 py-2 border-b border-slate-800 flex-shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-tiny font-semibold text-slate-300">
              {isSymbolEnumerable ? "Symbols" : "Datasets"}
            </h2>
            {isBrowsable && (
              <button
                type="button"
                title="Rescan data directories"
                onClick={handleRescan}
                disabled={rescanning}
                className="text-mini text-slate-400 hover:text-indigo-300 cursor-pointer disabled:opacity-50"
              >
                {rescanning ? "Rescanning…" : "Rescan"}
              </button>
            )}
          </div>
          <span className="text-mini text-slate-500">
            {isSymbolEnumerable
              ? `${visibleSymbols.length}${
                  symbols?.symbols && visibleSymbols.length !== symbols.symbols.length
                    ? `/${symbols.symbols.length}`
                    : ""
                } symbols`
              : isBrowsable
                ? `${files.length !== total ? `${files.length}/` : ""}${total.toLocaleString()} ${
                    catalog.searchQuery ? "matches" : "files"
                  }`
                : (activeProviderInfo?.label ?? activeProvider)}
          </span>
          {isBrowsable && catalog.currentDir && (
            <div
              className="text-mini text-slate-500 font-mono truncate"
              title={catalog.currentDir}
            >
              {catalog.currentDir}
            </div>
          )}
          {isBrowsable && (
            <div className="mt-1.5 flex gap-1 items-center">
              <input
                type="text"
                placeholder="Filter datasets…"
                value={filter}
                onChange={(e) => catalog.setQuery(e.target.value)}
                title="Search file and folder names below this folder"
                className="flex-1 min-w-0 bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-mini text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500"
              />
              <select
                aria-label="Sort datasets"
                value={sortKey}
                onChange={(e) => setSortKey(e.target.value as SortKey)}
                className="bg-slate-900 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300 outline-none focus:border-indigo-500 cursor-pointer"
              >
                {SORT_OPTIONS.map((o) => (
                  <option key={o.value} value={o.value}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
          )}
          {/* L9: symbol-browse controls (filter + market drill-down). */}
          {isSymbolEnumerable && (
            <div className="mt-1.5 flex gap-1 items-center">
              <input
                type="text"
                placeholder="Filter symbols…"
                value={symbolFilter}
                onChange={(e) => setSymbolFilter(e.target.value)}
                className="flex-1 min-w-0 bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-mini text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500"
              />
              {(symbols?.markets?.length ?? 0) > 0 && (
                <select
                  aria-label="Market"
                  value={symbolMarket}
                  onChange={(e) => setSymbolMarket(e.target.value)}
                  className="bg-slate-900 border border-slate-700 rounded px-1 py-0.5 text-mini text-slate-300 outline-none focus:border-indigo-500 cursor-pointer"
                >
                  <option value="">All</option>
                  {symbols?.markets.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              )}
            </div>
          )}
        </div>
        <div
          className="flex-1 overflow-y-auto outline-none"
          role={isBrowsable && visibleFiles.length > 0 ? "listbox" : undefined}
          aria-label={isBrowsable && visibleFiles.length > 0 ? "Datasets" : undefined}
          tabIndex={isBrowsable && visibleFiles.length > 0 ? 0 : undefined}
          onKeyDown={isBrowsable && visibleFiles.length > 0 ? handleKeyDown : undefined}
        >
          {/* L9: symbol-enumerable provider (library installed) — browse symbols. */}
          {isSymbolEnumerable ? (
            symbolsLoading ? (
              <div className="text-tiny text-slate-500 text-center py-4 animate-pulse">
                Loading symbols...
              </div>
            ) : (symbols?.symbols.length ?? 0) === 0 ? (
              <div className="px-3 py-4 text-tiny text-slate-500 space-y-2">
                <p className="text-slate-400">No symbols available.</p>
                {symbols?.reason && (
                  <p className="text-mini text-slate-500">{symbols.reason}</p>
                )}
              </div>
            ) : visibleSymbols.length === 0 ? (
              <div className="text-tiny text-slate-500 text-center py-4">
                No symbols match “{symbolFilter}”.
              </div>
            ) : (
              <>
                {visibleSymbols.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => handlePickSymbol(s)}
                    title={`Use ${activeProviderInfo?.data_source_prefix ?? `${activeProvider}:`}${s} in the active session`}
                    className="w-full text-left px-3 py-1.5 border-b border-slate-800/50 hover:bg-slate-800/50 cursor-pointer text-tiny text-slate-300 font-mono truncate"
                  >
                    {s}
                  </button>
                ))}
                {symbols?.truncated && (
                  <div className="px-3 py-2 text-mini text-slate-500">
                    Showing the first {symbols.symbols.length}. Filter or pick a market to narrow the list.
                  </div>
                )}
              </>
            )
          ) : loading ? (
            <div className="text-tiny text-slate-500 text-center py-4 animate-pulse">Loading datasets...</div>
          ) : !isBrowsable ? (
            <div className="px-3 py-4 text-tiny text-slate-500 space-y-2">
              <p className="text-slate-400">
                {activeProviderInfo?.available === false
                  ? `${activeProviderInfo?.label ?? activeProvider} is not installed in this environment.`
                  : `Provider available — browse by typing a symbol or universe in your run config.`}
              </p>
              {activeProviderInfo?.hint && (
                <p className="text-mini text-slate-500">{activeProviderInfo.hint}</p>
              )}
              {activeProviderInfo?.data_source_prefix && (
                <p className="text-mini text-slate-500 font-mono">
                  data_source: {activeProviderInfo.data_source_prefix}…
                </p>
              )}
            </div>
          ) : (
            <>
              {catalog.canGoUp && !catalog.searchQuery && (
                <button
                  type="button"
                  onClick={catalog.goUp}
                  className="w-full text-left px-3 py-1.5 border-b border-slate-800/50 hover:bg-slate-800/50 cursor-pointer text-tiny text-slate-400 flex items-center gap-1.5"
                >
                  <CornerLeftUp size={12} /> Up
                </button>
              )}
              {dirs.map((d) => (
                <button
                  key={d.path}
                  type="button"
                  onClick={() => catalog.openDir(d.path)}
                  title={d.path}
                  className="w-full text-left px-3 py-1.5 border-b border-slate-800/50 hover:bg-slate-800/50 cursor-pointer text-tiny text-slate-300 flex items-center gap-1.5"
                >
                  <Folder size={12} className="text-indigo-400/80 flex-shrink-0" />
                  <span className="truncate">{d.name}</span>
                </button>
              ))}
              {files.length === 0 && dirs.length === 0 && (
                <div className="text-tiny text-slate-500 text-center py-4">
                  {catalog.searchQuery
                    ? `No datasets match “${catalog.searchQuery}”.`
                    : "No datasets found. Add data directories to scan."}
                </div>
              )}
              {visibleFiles.map((f, i) => (
                <button
                  key={f.path}
                  role="option"
                  aria-selected={i === activeIndex}
                  onClick={() => {
                    setActiveIndex(i);
                    handleSelectFile(f);
                  }}
                  className={`w-full text-left px-3 py-2 border-b border-slate-800/50 hover:bg-slate-800/50 cursor-pointer ${
                    selected?.path === f.path ? "bg-slate-800" : ""
                  } ${i === activeIndex ? "ring-1 ring-inset ring-indigo-500/50" : ""}`}
                >
                  <div className="text-tiny text-slate-300 truncate">{f.name}</div>
                  <div className="text-mini text-slate-500 flex gap-2">
                    <span className="uppercase">{f.format}</span>
                    <span>{f.size_mb.toFixed(1)} MB</span>
                    {f.rows != null && <span>{f.rows.toLocaleString()} rows</span>}
                  </div>
                </button>
              ))}
              {catalog.hasMore && (
                <button
                  type="button"
                  onClick={catalog.loadMore}
                  disabled={catalog.loadingMore}
                  className="w-full px-3 py-2 text-mini text-indigo-300 hover:bg-slate-800/50 cursor-pointer disabled:opacity-50"
                >
                  {catalog.loadingMore
                    ? "Loading…"
                    : `Load more (${(total - files.length).toLocaleString()} left)`}
                </button>
              )}
            </>
          )}
        </div>
      </div>

      {/* Detail panel */}
      <div className="flex-1 flex flex-col overflow-hidden">
        <GetPrices />
        {!selected ? (
          <div className="flex-1 flex items-center justify-center">
            <span className="text-tiny text-slate-500">Select a dataset to view details</span>
          </div>
        ) : (
          <>
            {/* Header + tabs */}
            <div className="px-4 pt-3 pb-0 flex-shrink-0">
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <h3 className="text-snug font-semibold text-slate-200 truncate">{selected.name}</h3>
                  <p className="text-mini text-slate-500 font-mono mt-0.5 mb-2 truncate">{selected.path}</p>
                  {defaultNote && defaultNote.path === selected.path && (
                    <p role="status" className={`text-mini mb-1 ${defaultNote.ok ? "text-positive" : "text-red-400"}`}>
                      {defaultNote.text}
                    </p>
                  )}
                </div>
                {/* X19: Data Explorer -> session. */}
                <div className="flex gap-1 flex-shrink-0">
                  <button
                    type="button"
                    onClick={() => handleUseInNew(selected)}
                    title="Create a new RTS script that reads this dataset"
                    className="px-2 py-0.5 text-mini rounded border border-indigo-500/60 bg-indigo-500/10 text-indigo-300 hover:bg-indigo-500/20 cursor-pointer"
                  >
                    Use in new
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleSetDefault(selected)}
                    title="RTS scripts with no Import and no DataFile run on this dataset"
                    className="px-2 py-0.5 text-mini rounded border border-slate-700 bg-slate-800 text-slate-300 hover:border-indigo-500 hover:text-indigo-300 cursor-pointer"
                  >
                    Set as default data
                  </button>
                  <button
                    type="button"
                    onClick={() => handleSendToActive(selected)}
                    title="Set this as the active portfolio's data source"
                    className="px-2 py-0.5 text-mini rounded border border-slate-700 bg-slate-800 text-slate-300 hover:border-indigo-500 hover:text-indigo-300 cursor-pointer"
                  >
                    Send to active
                  </button>
                </div>
              </div>
              <TabBar
                tabs={DETAIL_TABS}
                value={detailTab}
                onChange={handleTabChange}
                ariaLabel="Dataset details"
                label={(tab) => tab.charAt(0).toUpperCase() + tab.slice(1)}
                className="border-b border-slate-800"
                size="mini"
              />
            </div>

            {/* Tab content */}
            <div className="flex-1 overflow-y-auto p-4">
              {detailTab === "info" && <InfoPanel file={selected} />}
              {detailTab === "preview" && (
                previewLoading ? (
                  <div className="text-tiny text-slate-500 animate-pulse">Loading preview...</div>
                ) : previewCache[selected.path] ? (
                  <DataPreviewTable preview={previewCache[selected.path]} />
                ) : (
                  <div className="text-tiny text-slate-500">No preview available</div>
                )
              )}
              {detailTab === "quality" && (
                qualityLoading ? (
                  <div className="text-tiny text-slate-500 animate-pulse">Reading the prices...</div>
                ) : typeof qualityCache[selected.path] === "object" ? (
                  <DataQualityPanel report={qualityCache[selected.path] as QualityReport} />
                ) : (
                  <div className="text-tiny text-slate-400">{qualityCache[selected.path] as string | undefined}</div>
                )
              )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

function InfoPanel({ file }: { file: DataFile }) {
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3">
        <MetadataCard label="Format" value={file.format.toUpperCase()} />
        <MetadataCard label="Size" value={`${file.size_mb.toFixed(1)} MB`} />
        <MetadataCard label="Rows" value={file.rows?.toLocaleString() ?? "—"} />
        <MetadataCard label="Columns" value={String(file.columns.length)} />
        {file.date_range && (
          <>
            <MetadataCard label="Start Date" value={file.date_range[0]} />
            <MetadataCard label="End Date" value={file.date_range[1]} />
          </>
        )}
      </div>

      {file.symbols.length > 0 && (
        <div>
          <h4 className="text-tiny font-semibold text-slate-400 mb-1">
            Symbols ({file.symbols.length})
          </h4>
          <div className="flex flex-wrap gap-1">
            {file.symbols.slice(0, 50).map((s) => (
              <span
                key={s}
                className="px-1.5 py-0.5 bg-slate-800 rounded text-mini text-slate-400 font-mono"
              >
                {s}
              </span>
            ))}
            {file.symbols.length > 50 && (
              <span className="text-mini text-slate-500">
                +{file.symbols.length - 50} more
              </span>
            )}
          </div>
        </div>
      )}

      {file.columns.length > 0 && (
        <div>
          <h4 className="text-tiny font-semibold text-slate-400 mb-1">Columns</h4>
          <div className="flex flex-wrap gap-1">
            {file.columns.map((c) => (
              <span
                key={c}
                className="px-1.5 py-0.5 bg-slate-800 rounded text-mini text-slate-400 font-mono"
              >
                {c}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function MetadataCard({ label, value }: { label: string; value: string }) {
  return (
    <div
      aria-label={`${label}: ${value}`}
      className="bg-slate-900 rounded-lg p-2 border border-slate-800"
    >
      <div className="text-mini text-slate-500">{label}</div>
      <div className="text-cozy text-slate-200 font-medium">{value}</div>
    </div>
  );
}
