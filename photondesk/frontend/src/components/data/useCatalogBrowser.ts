import { useCallback, useEffect, useRef, useState } from "react";
import { browseCatalog } from "@/api/data";
import type { CatalogSort, DataCatalogPage, DataFile } from "@/types/data";

const SEARCH_DEBOUNCE_MS = 250;

/**
 * B9: browse the data catalog one folder at a time, search below the current
 * folder on the server, and load further pages on demand. Shared by the Data
 * Explorer and the Data sidebar.
 */
export function useCatalogBrowser({
  provider = "local",
  pageSize = 200,
  sort = "name",
}: { provider?: string; pageSize?: number; sort?: CatalogSort } = {}) {
  const [dir, setDir] = useState<string | undefined>(undefined);
  const [query, setQuery] = useState("");
  const [searchQuery, setSearchQuery] = useState("");
  const [page, setPage] = useState<DataCatalogPage | null>(null);
  const [files, setFiles] = useState<DataFile[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadingMore, setLoadingMore] = useState(false);
  const [rescanning, setRescanning] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const refreshNext = useRef(false);
  // The folder the top level opens (the single data root, or null for a roots list).
  const topDir = useRef<string | null | undefined>(undefined);

  useEffect(() => {
    const t = setTimeout(() => setSearchQuery(query.trim()), SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(t);
  }, [query]);

  // A new provider starts again at the top level with no search.
  useEffect(() => {
    setDir(undefined);
    setQuery("");
    setSearchQuery("");
    topDir.current = undefined;
  }, [provider]);

  useEffect(() => {
    let cancelled = false;
    const refresh = refreshNext.current;
    refreshNext.current = false;
    setLoading(true);
    browseCatalog({
      provider,
      dir,
      query: searchQuery || undefined,
      sort,
      limit: pageSize,
      refresh,
    })
      .then((p) => {
        if (cancelled) return;
        if (dir === undefined) topDir.current = p.dir;
        setPage(p);
        setFiles(p.files);
      })
      .catch(() => {
        if (cancelled) return;
        setPage(null);
        setFiles([]);
      })
      .finally(() => {
        if (cancelled) return;
        setLoading(false);
        setRescanning(false);
      });
    return () => {
      cancelled = true;
    };
  }, [provider, dir, searchQuery, sort, pageSize, reloadKey]);

  const loadMore = useCallback(() => {
    setLoadingMore(true);
    browseCatalog({
      provider,
      dir,
      query: searchQuery || undefined,
      sort,
      limit: pageSize,
      offset: files.length,
    })
      .then((p) => setFiles((prev) => [...prev, ...p.files]))
      .catch(() => {})
      .finally(() => setLoadingMore(false));
  }, [provider, dir, searchQuery, sort, pageSize, files.length]);

  /** Re-read the disk (drops the server's cached search walk). */
  const rescan = useCallback(() => {
    refreshNext.current = true;
    setRescanning(true);
    setReloadKey((k) => k + 1);
  }, []);

  const openDir = useCallback((path: string) => setDir(path), []);
  const goUp = useCallback(() => setDir(page?.parent ?? undefined), [page]);

  return {
    query,
    setQuery,
    /** The (debounced) search the current listing was fetched with. */
    searchQuery,
    page,
    files,
    total: page?.total ?? 0,
    dirs: searchQuery ? [] : (page?.dirs ?? []),
    currentDir: page?.dir ?? null,
    canGoUp: dir !== undefined && dir !== topDir.current,
    hasMore: files.length < (page?.total ?? 0),
    loading,
    loadingMore,
    rescanning,
    loadMore,
    rescan,
    openDir,
    goUp,
  };
}
