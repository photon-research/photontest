import { apiGet, apiPost } from "./client";
import type { RtsCheckResult, RtsReference } from "@/types/rts";

export type RealTestCompatibilityClass =
  | "first-class"
  | "translated"
  | "recipe-required"
  | "live-rejected"
  | "unsupported";

export interface RealTestAuditFinding {
  compatibility_class: RealTestCompatibilityClass;
  path: string;
  construct: string;
  message: string;
  evidence?: string;
  suggested_alternative?: string;
  code?: string;
  source_span?: { start_line: number; end_line: number } | null;
  status?: string;
  replacement_or_recipe?: string;
}

export interface RealTestAuditReport {
  source_path: string;
  summary: Record<RealTestCompatibilityClass, number>;
  findings: RealTestAuditFinding[];
  import_notes: unknown[];
  reconciliation_status?: {
    status: string;
    schema_version: string;
    reason: string;
    levels: Record<string, string>;
  };
}

export interface RealTestAuditRequest {
  script_text: string;
  source_name?: string;
}

export async function auditRealTestScript(
  request: RealTestAuditRequest,
): Promise<RealTestAuditReport> {
  return apiPost<RealTestAuditReport>("/realtest/audit", request);
}

export interface ReconciliationArtifact {
  schema_version: string;
  status: string;
  case_id: string;
  source: Record<string, unknown>;
  realtest_exports: Record<string, unknown>;
  photontest_artifacts: Record<string, unknown>;
  mismatch_buckets: Record<string, number>;
  mismatches: Array<Record<string, unknown>>;
  artifact_summaries?: Record<string, unknown>;
}

export interface RatchetArtifact {
  schema: string;
  counts: Record<string, number>;
  economics: Record<string, number>;
  economics_derived?: Record<string, number>;
  inputs: Array<Record<string, unknown>>;
  window: Record<string, unknown>;
  harness_sha256?: string;
  commit?: string;
  source_commit?: string;
}

export async function getReconciliationArtifact(path: string): Promise<ReconciliationArtifact> {
  return apiGet<ReconciliationArtifact>(
    `/realtest/reconciliation-artifact?path=${encodeURIComponent(path)}`,
  );
}

export async function getRatchetArtifact(path: string): Promise<RatchetArtifact> {
  return apiGet<RatchetArtifact>(
    `/realtest/ratchet-artifact?path=${encodeURIComponent(path)}`,
  );
}

/** `photontest -check` on editor text; `path` is the script's file, if it has one. */
export async function checkRtsScript(
  sourceText: string,
  path: string | null,
  signal?: AbortSignal,
): Promise<RtsCheckResult> {
  return apiPost<RtsCheckResult>(
    "/realtest/check",
    { source_text: sourceText, path: path ?? undefined },
    { signal, timeoutMs: 20_000 },
  );
}

export async function getRtsLanguage(): Promise<RtsReference> {
  return apiGet<RtsReference>("/realtest/language");
}
