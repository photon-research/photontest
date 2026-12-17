import { useCallback, useEffect, useState } from "react";
import type { PythonStrategyCatalog, PythonStrategyContract, StrategyConfig } from "@/types/portfolio";
import { defaultStrategy } from "@/types/portfolio";
import { apiGet } from "@/api/client";
import StrategyCard from "./StrategyCard";
import PythonStrategyCard from "./PythonStrategyCard";
import type { PortfolioConfig } from "@/types/portfolio";

const ADVANCED_STRATEGY_KEYS = ["vars", "setup_skip", "quantity_expr"];
const ADVANCED_PORTFOLIO_KEYS = ["parameters", "library"];

export function detectAdvancedFeatures(config: PortfolioConfig | null): string[] {
  if (!config) return [];
  const found: string[] = [];
  for (const key of ADVANCED_PORTFOLIO_KEYS) {
    const val = (config as Record<string, unknown>)[key];
    if (val !== undefined && val !== null && (!Array.isArray(val) || val.length > 0) && (typeof val !== "object" || Object.keys(val as object).length > 0)) {
      found.push(key);
    }
  }
  for (const s of config.strategies ?? []) {
    for (const key of ADVANCED_STRATEGY_KEYS) {
      const val = (s as Record<string, unknown>)[key];
      if (val !== undefined && val !== null && val !== "") found.push(key);
    }
  }
  return [...new Set(found)];
}

interface Props {
  strategies: StrategyConfig[];
  onChange: (strategies: StrategyConfig[]) => void;
  portfolioConfig?: PortfolioConfig | null;
}

export default function StrategyEditor({ strategies, onChange, portfolioConfig }: Props) {
  const advancedFeatures = detectAdvancedFeatures(portfolioConfig ?? null);
  const [pythonCatalog, setPythonCatalog] = useState<PythonStrategyContract[]>([]);
  const [catalogError, setCatalogError] = useState("");

  const loadPythonCatalog = useCallback(async () => {
    try {
      const body = await apiGet<PythonStrategyCatalog>("/python-strategies");
      setPythonCatalog(body.strategies);
      setCatalogError("");
      return body.strategies;
    } catch {
      setCatalogError("Registered Python strategies are unavailable");
      return [];
    }
  }, []);

  useEffect(() => {
    if (pythonCatalog.length === 0 && strategies.some((strategy) => strategy.strategy_type === "python")) {
      void loadPythonCatalog();
    }
  }, [loadPythonCatalog, pythonCatalog.length, strategies]);

  const handleChange = useCallback(
    (index: number, updated: StrategyConfig) => {
      const next = [...strategies];
      next[index] = updated;
      onChange(next);
    },
    [strategies, onChange],
  );

  const handleRemove = useCallback(
    (index: number) => {
      onChange(strategies.filter((_, i) => i !== index));
    },
    [strategies, onChange],
  );

  const handleAdd = useCallback(() => {
    const nextNum = strategies.length + 1;
    onChange([...strategies, { ...defaultStrategy(), name: `Strategy_${nextNum}` }]);
  }, [strategies, onChange]);

  const handleAddPython = useCallback(async () => {
    const nextNum = strategies.length + 1;
    const catalog = pythonCatalog.length > 0 ? pythonCatalog : await loadPythonCatalog();
    const contract = catalog[0];
    if (!contract) return;
    const parameters = Object.fromEntries(
      Object.entries(contract?.parameter_schema ?? {}).map(([name, declaration]) => [name, declaration.default]),
    );
    onChange([...strategies, {
      ...defaultStrategy(),
      name: `Python_${nextNum}`,
      strategy_type: "python",
      python_strategy_id: contract?.strategy_id ?? null,
      python_parameters: parameters,
    }]);
  }, [loadPythonCatalog, onChange, pythonCatalog, strategies]);

  if (advancedFeatures.length > 0) {
    return (
      <div className="flex flex-col items-center justify-center h-full p-6 text-center" data-testid="advanced-features-notice">
        <div className="text-amber-300 text-sm font-medium mb-2">
          Advanced source features detected
        </div>
        <div className="text-slate-400 text-tiny max-w-sm">
          This session uses features not supported by the guided editor ({advancedFeatures.join(", ")}).
          Continue editing in Source mode to preserve all configuration.
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-2 p-2 overflow-y-auto">
      {strategies.length === 0 && (
        <div className="text-tiny text-slate-500 text-center py-4">
          No strategies — click "Add Strategy" to begin
        </div>
      )}
      {strategies.map((s, i) => s.strategy_type === "python" ? (
        <PythonStrategyCard key={`${s.name}-${i}`} strategy={s} index={i} catalog={pythonCatalog} onChange={handleChange} onRemove={handleRemove} />
      ) : (
        <StrategyCard key={`${s.name}-${i}`} strategy={s} index={i} sessionNames={Object.keys(portfolioConfig?.sessions ?? {})} onChange={handleChange} onRemove={handleRemove} />
      ))}
      <div className="grid grid-cols-2 gap-2">
        <button onClick={handleAdd} className="w-full py-1.5 rounded border border-dashed border-slate-700 text-tiny text-slate-500 hover:text-slate-300 hover:border-slate-500 cursor-pointer">+ Add Strategy</button>
        <button onClick={() => void handleAddPython()} className="w-full py-1.5 rounded border border-dashed border-indigo-800 text-tiny text-indigo-400 cursor-pointer">+ Add Python Strategy</button>
      </div>
      {catalogError && <div role="alert" className="text-mini text-amber-400">{catalogError}</div>}
    </div>
  );
}
