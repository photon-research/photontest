// Authored RTS in the Desk editor: live check results, the language reference
// served from the guide, and the script's file on disk.

import type { Session } from "./session";

/** One `photontest -check` finding (1-based line/col, end exclusive). */
export interface RtsDiagnostic {
  file: string;
  line: number;
  col: number;
  end_line: number;
  end_col: number;
  severity: "error" | "warning";
  code: string;
  message: string;
  /** False when it points into an Include'd file. */
  in_script: boolean;
}

export interface RtsCheckResult {
  diagnostics: RtsDiagnostic[];
  errors: number;
  warnings: number;
}

export interface RtsWord {
  name: string;
  doc: string;
  signature?: string;
}

export interface RtsReference {
  sections: RtsWord[];
  items: {
    settings: RtsWord[];
    import: RtsWord[];
    strategy: RtsWord[];
    group: RtsWord[];
  };
  functions: RtsWord[];
  fields: RtsWord[];
}

export interface RtsFileStatus {
  state: "same" | "changed" | "missing";
  disk_text: string | null;
  /** The file on disk now. */
  sha256: string | null;
  encoding: "utf-8" | "cp1252" | null;
  path: string;
}

export type RtsFileSaveResult =
  | { status: "saved"; session: Session }
  | { status: "changed_on_disk"; disk_text: string | null }
  | { status: "needs_utf8"; chars: string[]; encoding: string | null };

export interface RtsLineDiff {
  lines: { op: "same" | "del" | "add" | "gap"; a?: number; b?: number; text?: string }[];
  added: number;
  removed: number;
}
