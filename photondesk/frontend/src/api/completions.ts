import { apiGet } from "./client";

export interface ExpressionCompletion {
  label: string;
  detail: string;
  insert_text: string;
  kind: string;
}

export async function getCompletions(prefix: string, context: string = ""): Promise<ExpressionCompletion[]> {
  const params = new URLSearchParams();
  if (prefix) params.set("prefix", prefix);
  if (context) params.set("context", context);
  const qs = params.toString();
  return apiGet<ExpressionCompletion[]>(`/expressions/completions${qs ? `?${qs}` : ""}`);
}
