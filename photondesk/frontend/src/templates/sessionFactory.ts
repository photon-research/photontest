import { defaultPortfolioConfig, defaultStrategy, type StrategyConfig } from "@/types/portfolio";
import type { SessionCreate } from "@/types/session";
import type { BuiltInTemplate, BuiltInTemplateSession } from "./types";

export function createStarterStrategy(
  name: string,
  entrySetup: string,
  exitRule: string,
  overrides: Partial<StrategyConfig> = {},
) {
  return {
    ...defaultStrategy(),
    name,
    entry_setup: entrySetup,
    exit_rule: exitRule,
    ...overrides,
  };
}

export function createSessionPortfolioConfig(
  name: string,
  description: string,
  dataSource: string,
  strategies: StrategyConfig[],
  engineOptions: Record<string, unknown> = {},
) {
  const base = defaultPortfolioConfig();

  return {
    ...base,
    name,
    description,
    data_source: dataSource,
    strategies,
    engine_options: { ...base.engine_options, ...engineOptions },
  };
}

export function createTemplateSession(
  name: string,
  description: string,
  dataSource: string,
  strategies: StrategyConfig[],
  tags: string[],
  notes: string,
  engineOptions: Record<string, unknown> = {},
  dateRange?: { start_date: string; end_date: string },
): BuiltInTemplateSession {
  const portfolioConfig = createSessionPortfolioConfig(
    name,
    description,
    dataSource,
    strategies,
    engineOptions,
  );
  if (dateRange) {
    portfolioConfig.start_date = dateRange.start_date;
    portfolioConfig.end_date = dateRange.end_date;
  }

  return {
    name,
    notes,
    tags,
    data_source: dataSource,
    start_date: portfolioConfig.start_date,
    end_date: portfolioConfig.end_date,
    engine_options: portfolioConfig.engine_options,
    portfolio_config: portfolioConfig,
  };
}

export function buildSessionCreateFromTemplate(
  template: BuiltInTemplate,
  workspaceId: number,
): SessionCreate {
  return structuredClone({
    ...template.session,
    workspace_id: workspaceId,
  });
}

export function buildBlankPortfolioDraft(workspaceId: number): SessionCreate {
  const portfolioConfig = createSessionPortfolioConfig(
    "Blank PTS Script",
    "Starter scaffold for a new PTS script.",
    "demo_etf",
    [createStarterStrategy("Starter Strategy", "C > ma_20", "C < ma_20")],
  );

  return {
    name: "Blank PTS Script",
    workspace_id: workspaceId,
    portfolio_config: portfolioConfig,
    data_source: portfolioConfig.data_source,
    start_date: portfolioConfig.start_date,
    end_date: portfolioConfig.end_date,
    engine_options: portfolioConfig.engine_options,
    tags: ["starter"],
    notes: "starter material for a new portfolio test.",
  };
}
