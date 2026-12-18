import type { RtsFileStamp } from "./session";

export interface LibraryRoot {
  id: string;
  label: string;
  path: string;
  builtin: boolean;
  accessible: boolean;
}

export interface LibraryEntry {
  name: string;
  path: string;
  type: "dir" | "file";
  title?: string;
  description?: string;
  file_format?: "pts" | "py" | "rts";
  strategy_count?: number;
  children?: LibraryEntry[];
}

export interface LibraryLoadResult {
  portfolio_config: Record<string, unknown> | null;
  source_text: string;
  source_format: "pts" | "py" | "rts";
  metadata: {
    title: string;
    description: string;
    symbols?: string[];
    engine_options?: Record<string, unknown>;
    strategy_count: number;
    file_path: string;
  };
  error?: string;
  /** Absolute path of an .rts file. */
  origin_path?: string | null;
  /** The .rts file as read (encoding, line ending, size, hash). */
  origin_file?: RtsFileStamp | null;
  /** First-run starter only: still the shipped example, so it runs once when its tab opens. */
  run_on_open?: boolean;
}
