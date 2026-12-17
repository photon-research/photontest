import { apiGet } from "./client";

export interface ExpressionVariable {
  name: string;
  description: string;
  category: string;
}

export interface ExpressionFunction {
  name: string;
  args: string;
  description: string;
}

export interface ExpressionIndicator {
  pattern: string;
  example: string;
  description: string;
}

export interface ExpressionReferenceData {
  variables: ExpressionVariable[];
  functions: ExpressionFunction[];
  indicators: ExpressionIndicator[];
  operators: string[];
}

export async function getExpressionReference(): Promise<ExpressionReferenceData> {
  return apiGet<ExpressionReferenceData>("/expressions/reference");
}
