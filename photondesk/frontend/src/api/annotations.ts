import { apiGet, apiPut, apiDelete } from "./client";
import type { TradeAnnotation, TradeAnnotationUpdate } from "@/types/annotation";

export async function listAnnotations(
  sessionId: string,
  runId: string,
): Promise<TradeAnnotation[]> {
  return apiGet<TradeAnnotation[]>(`/sessions/${sessionId}/runs/${runId}/annotations`);
}

export async function upsertAnnotation(
  sessionId: string,
  runId: string,
  tradeIndex: number,
  data: TradeAnnotationUpdate,
): Promise<TradeAnnotation> {
  return apiPut<TradeAnnotation>(
    `/sessions/${sessionId}/runs/${runId}/annotations/${tradeIndex}`,
    data,
  );
}

export async function deleteAnnotation(
  sessionId: string,
  runId: string,
  tradeIndex: number,
): Promise<void> {
  return apiDelete(`/sessions/${sessionId}/runs/${runId}/annotations/${tradeIndex}`);
}
