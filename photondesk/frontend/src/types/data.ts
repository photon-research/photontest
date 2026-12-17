export interface DataFile {
  path: string;
  name: string;
  format: string;
  size_mb: number;
  modified: string | null;
  rows: number | null;
  columns: string[];
  symbols: string[];
  date_range: [string, string] | null;
}

export interface DataDir {
  path: string;
  name: string;
}

export type CatalogSort = "name" | "size" | "rows" | "modified";

/**
 * B9: one page of the local data catalog. Browsing lists one directory level
 * (`dirs` + its `files`); a search lists matching files below `dir`.
 */
export interface DataCatalogPage {
  /** Directory shown; null for the list of data roots. */
  dir: string | null;
  /** One level up inside the data roots; null at a root. */
  parent: string | null;
  dirs: DataDir[];
  files: DataFile[];
  /** Matching files across all pages. */
  total: number;
  offset: number;
  limit: number;
}

export interface DataPreview {
  path: string;
  columns: string[];
  rows: Record<string, string | null>[];
  row_count: number | null;
}

export interface DataProvider {
  id: string;
  label: string;
  /** Can the GUI list this provider's datasets as files (local-file scan). */
  browsable: boolean;
  /** Is the backing library/catalog available right now. */
  available: boolean;
  /** `data_source` prefix used in a run config (e.g. "flexdata:"). null for local. */
  data_source_prefix: string | null;
  hint: string;
  /**
   * L9: can this provider's *symbols* be enumerated here (lib installed + has a
   * listing API, e.g. flexdata)? When true the UI offers a "Browse symbols"
   * affordance; otherwise it offers the type-a-symbol affordance.
   */
  symbol_enumerable: boolean;
}

/** L9: enumerated symbols for a provider (honest empty + reason when missing). */
export interface DataSymbols {
  provider: string;
  available: boolean;
  symbols: string[];
  markets: string[];
  truncated: boolean;
  reason: string | null;
}
