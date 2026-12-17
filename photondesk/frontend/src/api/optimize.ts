import { apiGet, apiPost } from "./client";
import type {
  OptimizeSpec,
  WalkForwardOptimizeSpec,
  OptimizationOut,
} from "@/types/optimize";

export async function createOptimization(
  sessionId: string,
  spec: OptimizeSpec,
): Promise<OptimizationOut> {
  return apiPost<OptimizationOut>(`/sessions/${sessionId}/optimizations`, { spec });
}

export async function createWalkForwardOptimization(
  sessionId: string,
  spec: WalkForwardOptimizeSpec,
): Promise<OptimizationOut> {
  return apiPost<OptimizationOut>(`/sessions/${sessionId}/optimizations/walk-forward`, spec);
}

export async function getOptimization(
  sessionId: string,
  optId: string,
): Promise<OptimizationOut> {
  return apiGet<OptimizationOut>(`/sessions/${sessionId}/optimizations/${optId}`);
}

export async function listOptimizations(sessionId: string): Promise<OptimizationOut[]> {
  return apiGet<OptimizationOut[]>(`/sessions/${sessionId}/optimizations`);
}

export async function cancelOptimization(
  sessionId: string,
  optId: string,
): Promise<OptimizationOut> {
  const resp = await fetch(`/api/sessions/${sessionId}/optimizations/${optId}`, {
    method: "DELETE",
  });
  if (!resp.ok) throw new Error(`${resp.status}: ${await resp.text()}`);
  return resp.json();
}

export async function resumeOptimization(
  sessionId: string,
  optId: string,
): Promise<OptimizationOut> {
  return apiPost<OptimizationOut>(`/sessions/${sessionId}/optimizations/${optId}/resume`);
}

