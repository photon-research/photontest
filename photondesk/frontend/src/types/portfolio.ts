export interface StrategyConfig {
  name: string;
  position_mode?: "orders" | "target";
  is_tracker?: boolean;
  side: "long" | "short";
  entry_setup: string;
  decision_timeframe?: string | null;
  daily_setup?: string | null;
  session?: string | null;
  exit_rule: string;
  setup_score: string | null;
  max_positions: number;
  qty_type: "percent" | "weight" | "fraction" | "money" | "value" | "shares";
  quantity: number;
  slippage: string | null;
  indicators: string[];
  group: string | null;
  entry_limit: string | null;
  entry_stop: string | null;
  entry_order_tif?: "bar" | "day" | null;
  exit_limit: string | null;
  exit_stop: string | null;
  exit_limit_tif?: "bar" | "day" | null;
  exit_stop_tif?: "bar" | "day" | null;
  quantity_expr: string | null;
  exit_qty: string | null;
  exit_limit_qty: string | null;
  exit_stop_qty: string | null;
  entry_score: string | null;
  qty_final: string | null;
  strategy_type?: "dsl" | "python";
  python_strategy_id?: string | null;
  python_parameters?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface PythonParameterContract {
  type: "int" | "float" | "str" | "bool";
  default: unknown;
  minimum: number | null;
  maximum: number | null;
  choices: unknown[] | null;
  description: string;
}

export interface PythonStrategyContract {
  strategy_id: string;
  strategy_version: string;
  content_sha256: string;
  parameter_schema: Record<string, PythonParameterContract>;
  required_timeframes: string[];
  warmup_bars: number;
  signal_timing: string;
  decision_timing: string;
  trust: string;
  live_support: string;
}

export interface PythonStrategyCatalog {
  execution_boundary: string;
  remote_source_execution: string;
  live_support: string;
  strategies: PythonStrategyContract[];
}

export interface PortfolioConfig {
  name: string;
  description: string;
  strategies: StrategyConfig[];
  initial_capital: number;
  data_source: string;
  start_date: string;
  end_date: string;
  benchmark_source: string | null;
  engine_options: Record<string, unknown>;
  sessions?: Record<string, string>;
  include_lists?: Record<string, string[]>;
  data_definitions?: Record<string, { expression: string; bar_size: string; [key: string]: unknown }>;
  [key: string]: unknown;
}

export function defaultStrategy(): StrategyConfig {
  return {
    name: "Strategy_1",
    position_mode: "orders",
    side: "long",
    entry_setup: "C > ma_20",
    exit_rule: "C < ma_20",
    setup_score: null,
    max_positions: 5,
    qty_type: "percent",
    quantity: 0.2,
    slippage: null,
    indicators: ["ma"],
    group: null,
    entry_limit: null,
    entry_stop: null,
    exit_limit: null,
    exit_stop: null,
    quantity_expr: null,
    exit_qty: null,
    exit_limit_qty: null,
    exit_stop_qty: null,
    entry_score: null,
    qty_final: null,
    strategy_type: "dsl",
    python_strategy_id: null,
    python_parameters: {},
  };
}

export function defaultPortfolioConfig(): PortfolioConfig {
  return {
    name: "Untitled",
    description: "",
    strategies: [defaultStrategy()],
    initial_capital: 100000,
    data_source: "",
    start_date: "2020-01-01",
    end_date: "2024-01-01",
    benchmark_source: null,
    engine_options: {},
  };
}
