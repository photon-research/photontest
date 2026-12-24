// Metric column metadata for the comparison workbench.
//
// The backend registry (GET /api/metrics/registry) is the source of order,
// labels, groups, stored units and polarity. Until it loads (or if it fails)
// the local METRIC_META registry is used, so the table always renders.

import { useEffect, useState } from "react";
import { getMetricRegistry } from "@/api/compare";
import { METRIC_META, METRIC_GROUPS, money, num1, num2, int, plainInt, pctRaw, pctFromFraction, keyPctRaw, keyPctFromFraction } from "@/utils/metricFormat";
import type { GoodDirection, MetricRegistry, MetricUnit } from "@/types/compare";

export interface MetricColumnMeta {
  key: string;
  label: string;
  group: string;
  polarity: GoodDirection;
  description: string;
  format: (value: number) => string;
  /** Name and format in a copied or saved table: what they were before the screen got plainer ones. */
  fileLabel: string;
  fileFormat: (value: number) => string;
  /** Stored unit from the engine registry (absent in the local fallback). */
  unit?: MetricUnit;
}

/** Renamed on screen; their key is the name saved tables always had. */
const RENAMED = new Set(["CAGR", "MaxDD", "PctWins", "ProfitFactor", "Final Equity"]);
const FILE_FORMAT = new Map([[int, plainInt], [keyPctRaw, pctRaw], [keyPctFromFraction, pctFromFraction]]);

export const UNIT_FORMAT: Record<MetricUnit, (value: number) => string> = {
  money,
  pct: pctRaw,
  fraction: pctFromFraction,
  ratio: num2,
  int,
  count: num1,
};

/** The key percentages read with one decimal everywhere, their last-year twins ("MaxDD_1y") too. */
const KEY_PERCENTS = new Set(["CAGR", "ROR", "MaxDD", "PctWins"]);
const KEY_FORMAT: Partial<Record<MetricUnit, (value: number) => string>> = { pct: keyPctRaw, fraction: keyPctFromFraction };

export interface ResolvedRegistry {
  groups: string[];
  metrics: MetricColumnMeta[];
  byKey: Map<string, MetricColumnMeta>;
}

function resolve(shown: Omit<MetricColumnMeta, "fileLabel" | "fileFormat">[], groups: string[]): ResolvedRegistry {
  const metrics = shown.map((m) => ({ ...m, fileLabel: RENAMED.has(m.key) ? m.key : m.label, fileFormat: FILE_FORMAT.get(m.format) ?? m.format }));
  return { groups, metrics, byKey: new Map(metrics.map((m) => [m.key, m])) };
}

export const FALLBACK_REGISTRY: ResolvedRegistry = resolve(
  Object.entries(METRIC_META).map(([key, meta]) => ({
    key,
    label: meta.label,
    group: meta.group,
    polarity: meta.polarity,
    description: meta.desc ?? "",
    format: meta.format,
  })),
  [...METRIC_GROUPS],
);

export function resolveRegistry(payload: MetricRegistry): ResolvedRegistry {
  return resolve(
    payload.metrics.map((m) => ({
      key: m.key,
      label: m.label,
      group: m.group,
      polarity: m.good_direction,
      description: m.description,
      format: (KEY_PERCENTS.has(m.key.replace(/_1y$/, "")) ? KEY_FORMAT[m.unit] : undefined) ?? UNIT_FORMAT[m.unit] ?? num2,
      unit: m.unit,
    })),
    payload.groups,
  );
}

/** Metadata for any key; unknown engine keys get a plain two-decimal column. */
/** The worst and best point of a trade are left out where the run did not record them. */
export const notRecorded = (key: string, value: unknown) => (key === "MAE" || key === "MFE") && typeof value !== "number";

export function metricMeta(registry: ResolvedRegistry, key: string): MetricColumnMeta {
  return (
    registry.byKey.get(key) ?? {
      key,
      label: key,
      group: "Other",
      polarity: "neutral",
      description: "",
      format: num2,
      fileLabel: key,
      fileFormat: num2,
    }
  );
}

let loaded: ResolvedRegistry | null = null;
let pending: Promise<ResolvedRegistry> | null = null;

export function loadMetricRegistry(): Promise<ResolvedRegistry> {
  if (loaded) return Promise.resolve(loaded);
  pending ??= getMetricRegistry()
    .then((payload) => {
      loaded = resolveRegistry(payload);
      return loaded;
    })
    .catch(() => {
      pending = null;
      return FALLBACK_REGISTRY;
    });
  return pending;
}

/** The engine metric registry, with the local fallback until it has loaded. */
export function useMetricRegistry(): ResolvedRegistry {
  const [registry, setRegistry] = useState<ResolvedRegistry>(loaded ?? FALLBACK_REGISTRY);
  useEffect(() => {
    let active = true;
    void loadMetricRegistry().then((r) => { if (active) setRegistry(r); });
    return () => { active = false; };
  }, []);
  return registry;
}

/** Column presets for the workbench (RealTest-style defaults first). */
export const COLUMN_PRESETS: Record<string, string[]> = {
  "RealTest default": [
    "NetProfit", "ROR", "MaxDD", "MAR", "Sharpe", "Trades", "PctWins",
    "Expectancy", "ProfitFactor", "AvgExposure", "Periods",
  ],
  Risk: ["ROR", "MaxDD", "MAR", "Sharpe", "Sortino", "Volatility", "UlcerIndex", "VaR99", "KRatio"],
  Trading: ["Trades", "Trades_per_year", "PctWins", "Expectancy", "ProfitFactor", "AvgWin", "AvgLoss", "WinLen", "LossLen", "TharpSQN"],
};

export const DEFAULT_COLUMNS = COLUMN_PRESETS["RealTest default"];

/** Default columns of the strategy drill-down (RealTest strategy table). */
export const DEFAULT_STRATEGY_COLUMNS = [
  "NetProfit", "ROR", "MaxDD", "MAR", "Sharpe", "Trades", "PctWins",
  "Expectancy", "ProfitFactor", "AvgExposure",
];
