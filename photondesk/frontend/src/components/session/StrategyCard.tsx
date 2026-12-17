import { useState, useCallback } from "react";
import { X, ChevronDown, ChevronRight } from "lucide-react";
import type { StrategyConfig } from "@/types/portfolio";
import ExpressionField from "./ExpressionField";

interface Props {
  strategy: StrategyConfig;
  index: number;
  sessionNames?: string[];
  onChange: (index: number, strategy: StrategyConfig) => void;
  onRemove: (index: number) => void;
}

export default function StrategyCard({ strategy, index, onChange, onRemove, sessionNames = [] }: Props) {
  const [showAdvanced, setShowAdvanced] = useState(false);
  const indicators = Array.isArray(strategy.indicators) ? strategy.indicators : [];

  const update = useCallback(
    (field: keyof StrategyConfig, value: unknown) => {
      onChange(index, { ...strategy, [field]: value });
    },
    [strategy, index, onChange],
  );

  return (
    <div className="border border-slate-700 rounded bg-slate-900/50 p-3">
      {/* Header */}
      <div className="flex items-center gap-2 mb-2">
        <input
          type="text"
          aria-label="Strategy name"
          value={strategy.name}
          onChange={(e) => update("name", e.target.value)}
          className="flex-1 bg-slate-800 rounded px-2 py-0.5 text-tiny text-slate-200 font-medium border border-slate-700 focus:border-indigo-500 focus:outline-none"
        />
        {strategy.is_tracker === true && (
          <span className="text-mini text-slate-300" title="Analytic strategy excluded from the portfolio account">Tracker</span>
        )}
        <input
          type="text"
          aria-label="Strategy group"
          value={strategy.group ?? ""}
          onChange={(e) => update("group", e.target.value || null)}
          placeholder="group"
          className="w-20 bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none"
        />
        <select
          aria-label="Strategy side"
          value={strategy.side}
          onChange={(e) => update("side", e.target.value)}
          className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none"
        >
          <option value="long">long</option>
          <option value="short">short</option>
        </select>
        <button
          onClick={() => onRemove(index)}
          title="Remove strategy"
          aria-label="Remove strategy"
          className="text-slate-500 hover:text-red-400 cursor-pointer px-1 inline-flex items-center"
        >
          <X size={12} />
        </button>
      </div>

      <label className="flex items-center gap-2 mb-2 text-tiny text-slate-400">
        Strategy timeframe
        <select
          aria-label="Strategy timeframe"
          value={strategy.decision_timeframe ?? ""}
          onChange={(e) => onChange(index, {
            ...strategy,
            decision_timeframe: e.target.value || undefined,
            // an explicit decision clock replaces a weekly/monthly bar_size (bar_size "daily" is itself a Daily clock)
            ...(e.target.value ? { bar_size: undefined } : {}),
          })}
          className="bg-slate-800 rounded px-2 py-1 text-slate-200 border border-slate-700"
        >
          <option value="">Use existing bar settings</option>
          {["1m", "2m", "5m", "10m", "15m", "20m", "30m", "1h", "4h", "8h", "1d", "1w", "1mo"].map((timeframe) => (
            <option key={timeframe} value={timeframe}>{timeframe}</option>
          ))}
        </select>
      </label>

      {(sessionNames.length > 0 || strategy.session) && (
        <label className="flex items-center gap-2 mb-2 text-tiny text-slate-400">
          Session
          <select aria-label="Strategy session" value={strategy.session ?? ""}
            onChange={(e) => update("session", e.target.value || undefined)}
            className="bg-slate-800 rounded px-2 py-1 text-slate-200 border border-slate-700">
            <option value="">Full session</option>
            {[...new Set([...sessionNames, ...(strategy.session ? [strategy.session] : [])])].map((name) => (
              <option key={name} value={name}>{name}</option>
            ))}
          </select>
        </label>
      )}

      {/* Core expression fields */}
      <div className="grid grid-cols-1 gap-2">
        <ExpressionField
          label="Entry Setup"
          value={strategy.entry_setup}
          onChange={(v) => update("entry_setup", v)}
          placeholder="e.g. C > ma_20 & rsi_14 < 30"
        />
        <ExpressionField
          label="Exit Rule"
          value={strategy.exit_rule}
          onChange={(v) => update("exit_rule", v)}
          placeholder="e.g. C < ma_20 | bars_held >= 10"
        />
        <ExpressionField
          label="Setup Score"
          value={strategy.setup_score ?? ""}
          onChange={(v) => update("setup_score", v || null)}
          placeholder="e.g. -rsi_14 (lower = higher priority)"
          optional
        />
      </div>

      {/* Position sizing row */}
      <div className="flex items-end gap-2 mt-2">
        <div className="flex flex-col gap-0.5">
          <label className="text-mini text-slate-500 font-medium">Max Positions</label>
          <input
            type="number"
            aria-label="Max positions"
            value={strategy.max_positions}
            onChange={(e) => update("max_positions", Number(e.target.value))}
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-16"
          />
        </div>
        <div className="flex flex-col gap-0.5">
          <label className="text-mini text-slate-500 font-medium">Qty Type</label>
          <select
            aria-label="Quantity type"
            value={strategy.qty_type}
            onChange={(e) => update("qty_type", e.target.value)}
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none"
          >
            <option value="percent">percent</option>
            <option value="fraction">fraction</option>
            <option value="money">money</option>
            <option value="shares">shares</option>
          </select>
        </div>
        <div className="flex flex-col gap-0.5">
          <label className="text-mini text-slate-500 font-medium">
            Quantity
            {strategy.qty_type === "percent" && (
              <span className="ml-1 text-slate-500" title="Percent quantities are stored as decimal fractions">
                ({strategy.quantity} = {strategy.quantity * 100}% of equity)
              </span>
            )}
          </label>
          <input
            type="number"
            aria-label="Quantity"
            step="0.01"
            value={strategy.quantity}
            onChange={(e) => update("quantity", Number(e.target.value))}
            className="bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none w-20"
          />
        </div>
      </div>

      {/* Indicators */}
      <div className="mt-2">
        <label className="text-mini text-slate-500 font-medium">Indicators</label>
        <input
          type="text"
          aria-label="Indicators"
          value={indicators.join(", ")}
          onChange={(e) =>
            update(
              "indicators",
              e.target.value.split(",").map((s) => s.trim()).filter(Boolean),
            )
          }
          placeholder="Comma-separated: ma, rsi, atr"
          className="w-full bg-slate-800 rounded px-2 py-0.5 text-mini text-slate-300 border border-slate-700 focus:border-indigo-500 focus:outline-none mt-0.5"
        />
      </div>

      {/* Advanced orders (collapsible) */}
      <button
        onClick={() => setShowAdvanced(!showAdvanced)}
        className="mt-2 text-mini text-slate-500 hover:text-slate-300 cursor-pointer inline-flex items-center gap-1"
        aria-expanded={showAdvanced}
      >
        {showAdvanced ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
        Advanced Orders
      </button>
      {showAdvanced && (
        <div className="grid grid-cols-2 gap-2 mt-1">
          <ExpressionField label="Daily Setup" value={strategy.daily_setup ?? ""} onChange={(v) => update("daily_setup", v || undefined)} optional />
          <ExpressionField label="Entry Limit" value={strategy.entry_limit ?? ""} onChange={(v) => update("entry_limit", v || null)} optional />
          <ExpressionField label="Entry Stop" value={strategy.entry_stop ?? ""} onChange={(v) => update("entry_stop", v || null)} optional />
          <label className="flex flex-col gap-0.5 text-mini text-slate-500 font-medium">
            Entry Order TIF
            <select
              aria-label="Entry order TIF"
              value={strategy.entry_order_tif ?? "bar"}
              onChange={(e) => update("entry_order_tif", e.target.value === "bar" ? undefined : e.target.value)}
              className="bg-slate-800 rounded px-2 py-1 text-slate-200 border border-slate-700 font-normal"
            >
              <option value="bar">Bar</option>
              <option value="day">Day</option>
            </select>
          </label>
          <ExpressionField label="Exit Limit" value={strategy.exit_limit ?? ""} onChange={(v) => update("exit_limit", v || null)} optional />
          <ExpressionField label="Exit Stop" value={strategy.exit_stop ?? ""} onChange={(v) => update("exit_stop", v || null)} optional />
          <label className="flex flex-col gap-0.5 text-mini text-slate-500 font-medium">
            Exit Limit TIF
            <select
              aria-label="Exit limit TIF"
              value={strategy.exit_limit_tif ?? "bar"}
              onChange={(e) => update("exit_limit_tif", e.target.value === "bar" ? undefined : e.target.value)}
              className="bg-slate-800 rounded px-2 py-1 text-slate-200 border border-slate-700 font-normal"
            >
              <option value="bar">Bar</option>
              <option value="day">Day</option>
            </select>
          </label>
          <label className="flex flex-col gap-0.5 text-mini text-slate-500 font-medium">
            Exit Stop TIF
            <select
              aria-label="Exit stop TIF"
              value={strategy.exit_stop_tif ?? "bar"}
              onChange={(e) => update("exit_stop_tif", e.target.value === "bar" ? undefined : e.target.value)}
              className="bg-slate-800 rounded px-2 py-1 text-slate-200 border border-slate-700 font-normal"
            >
              <option value="bar">Bar</option>
              <option value="day">Day</option>
            </select>
          </label>
          <ExpressionField label="Slippage" value={strategy.slippage ?? ""} onChange={(v) => update("slippage", v || null)} optional />
          <ExpressionField label="Quantity Expr" value={strategy.quantity_expr ?? ""} onChange={(v) => update("quantity_expr", v || null)} optional />
          <ExpressionField label="Exit Qty Fraction" value={strategy.exit_qty ?? ""} onChange={(v) => update("exit_qty", v || null)} optional />
          <ExpressionField label="Exit Limit Qty Fraction" value={strategy.exit_limit_qty ?? ""} onChange={(v) => update("exit_limit_qty", v || null)} optional />
          <ExpressionField label="Exit Stop Qty Fraction" value={strategy.exit_stop_qty ?? ""} onChange={(v) => update("exit_stop_qty", v || null)} optional />
          <ExpressionField label="Entry Score" value={strategy.entry_score ?? ""} onChange={(v) => update("entry_score", v || null)} optional />
          <ExpressionField label="Qty Final (Shares)" value={strategy.qty_final ?? ""} onChange={(v) => update("qty_final", v || null)} optional />
        </div>
      )}
    </div>
  );
}
