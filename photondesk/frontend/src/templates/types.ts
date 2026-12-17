import type { PortfolioConfig } from "@/types/portfolio";

export type BuiltInTemplateCategory = "teaching" | "diagnostic";
export type BuiltInTemplateComplexity = "starter" | "intermediate" | "advanced";
export type BuiltInTemplateScope = "single" | "multi";

export interface BuiltInTemplateSession {
  name: string;
  notes: string;
  tags: string[];
  data_source: string;
  start_date: string;
  end_date: string;
  engine_options: Record<string, unknown>;
  portfolio_config: PortfolioConfig;
}

export interface BuiltInTemplate {
  id: string;
  title: string;
  description: string;
  category: BuiltInTemplateCategory;
  tags: string[];
  data_source: string;
  instrument_scope: BuiltInTemplateScope;
  complexity: BuiltInTemplateComplexity;
  recommended: boolean;
  session: BuiltInTemplateSession;
}
