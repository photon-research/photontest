import { apiGet, apiPost } from "./client";
import type {
  CatalogSort,
  DataCatalogPage,
  DataFile,
  DataPreview,
  DataProvider,
  DataSymbols,
} from "@/types/data";

export interface CatalogRequest {
  provider?: string;
  /** Directory to browse (omit for the data roots). */
  dir?: string;
  /** Substring search below `dir` (recursive). */
  query?: string;
  /** List every file below `dir` instead of one level. */
  recursive?: boolean;
  sort?: CatalogSort;
  offset?: number;
  limit?: number;
  /** Re-walk the disk for recursive listings. */
  refresh?: boolean;
}

/** B9: one page of the data catalog (browse a folder or search below it). */
export async function browseCatalog(req: CatalogRequest = {}): Promise<DataCatalogPage> {
  const params = new URLSearchParams();
  if (req.provider) params.set("provider", req.provider);
  if (req.dir) params.set("dir", req.dir);
  if (req.query) params.set("query", req.query);
  if (req.recursive) params.set("recursive", "true");
  if (req.sort && req.sort !== "name") params.set("sort", req.sort);
  if (req.offset) params.set("offset", String(req.offset));
  if (req.limit != null) params.set("limit", String(req.limit));
  if (req.refresh) params.set("refresh", "true");
  const qs = params.toString();
  return apiGet<DataCatalogPage>(`/data/catalog${qs ? `?${qs}` : ""}`);
}

/**
 * Flat list of data files (first `limit` matches, all folders). Pass `query`
 * to search on the server; the full catalog can hold 100k+ files.
 */
export async function listDatasets(
  provider?: string,
  refresh = false,
  query?: string,
  limit = 500,
): Promise<DataFile[]> {
  const page = await browseCatalog({ provider, refresh, query, recursive: true, limit });
  return page.files;
}

export async function listProviders(): Promise<DataProvider[]> {
  return apiGet<DataProvider[]>("/data/providers");
}

/**
 * L9: enumerate a provider's symbols (when its backing library is installed).
 * Always resolves to an honest payload — empty `symbols` + a `reason` when the
 * provider's symbols can't be listed here.
 */
export async function listSymbols(
  provider: string,
  opts: { market?: string; query?: string; limit?: number } = {},
): Promise<DataSymbols> {
  const params = new URLSearchParams({ provider });
  if (opts.market) params.set("market", opts.market);
  if (opts.query) params.set("query", opts.query);
  if (opts.limit != null) params.set("limit", String(opts.limit));
  return apiGet<DataSymbols>(`/data/symbols?${params.toString()}`);
}

export async function previewDataset(
  path: string,
  rows: number = 10,
): Promise<DataPreview> {
  return apiGet<DataPreview>(
    `/data/preview?path=${encodeURIComponent(path)}&rows=${rows}`,
  );
}

/** What looks wrong in a file's prices, as `photontest data check` says it. `wrong` false: good to know, may be right. */
export interface QualityReport {
  source: string;
  symbols: number;
  bars: number;
  first: string;
  last: string;
  wrong: number;
  findings: { title: string; meaning: string; wrong: boolean; count: number; unit: string; rows: { name: string; text: string }[] }[];
  columns: Record<string, { filled: number; lowest: number | null; highest: number | null; average: number | null }>;
  notes: string[];
}

export async function checkDataQuality(path: string): Promise<QualityReport> {
  return apiPost<QualityReport>("/data/quality", { path });
}

/** Free daily prices saved on this computer; `start` and `end` span all symbols, `behind` has the last day of late ones. */
export interface YahooPrices {
  symbols: string[];
  start: string;
  end: string;
  folder: string;
  behind: Record<string, string>;
}

/** Download daily Yahoo prices, or bring the saved ones up to date. */
export async function getYahooPrices(symbols: string[]): Promise<YahooPrices> {
  return apiPost<YahooPrices>("/data/yahoo", { symbols });
}
