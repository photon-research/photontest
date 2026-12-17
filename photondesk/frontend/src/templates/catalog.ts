import type { StrategyConfig } from "@/types/portfolio";
import type { BuiltInTemplate } from "./types";
import { createStarterStrategy, createTemplateSession } from "./sessionFactory";
import sharedStarterCatalog from "../../../../photontest/examples/data/strategy_library_presets.json";

type SharedStarterEntry = {
  source_example: string;
  portfolio_config: {
    name: string;
    description: string;
    data_source: string;
    strategies: (Pick<StrategyConfig, "name"> & Partial<StrategyConfig>)[];
    engine_options?: Record<string, unknown>;
    start_date?: string;
    end_date?: string;
  };
  frontend: Omit<BuiltInTemplate, "id" | "data_source" | "session">;
};

const sharedStarters = sharedStarterCatalog.starters as unknown as Record<string, SharedStarterEntry>;

export const TEMPLATE_CATALOG: BuiltInTemplate[] = Object.entries(sharedStarters).map(
  ([id, entry]) => {
    const config = entry.portfolio_config;
    const presentation = entry.frontend;
    const strategies = config.strategies.map((strategy) =>
      createStarterStrategy(
        strategy.name,
        strategy.entry_setup ?? "",
        strategy.exit_rule ?? "",
        strategy as Partial<StrategyConfig>,
      ),
    );
    const notes = config.data_source.startsWith("demo_")
      ? `Starter example. ${config.description} Canonical source: ${entry.source_example}. Synthetic data; no performance evidence.`
      : `Starter example. ${config.description} Canonical source: ${entry.source_example}. Uses ${config.data_source}; provide eligible data through that provider.`;

    return {
      id,
      ...presentation,
      data_source: config.data_source,
      session: createTemplateSession(
        config.name,
        config.description,
        config.data_source,
        strategies,
        presentation.tags,
        notes,
        config.engine_options ?? {},
        config.start_date && config.end_date
          ? { start_date: config.start_date, end_date: config.end_date }
          : undefined,
      ),
    };
  },
);
