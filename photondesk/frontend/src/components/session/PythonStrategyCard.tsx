import { useCallback } from "react";
import { X } from "lucide-react";
import type { PythonStrategyContract, StrategyConfig } from "@/types/portfolio";

interface Props {
  strategy: StrategyConfig;
  index: number;
  catalog: PythonStrategyContract[];
  onChange: (index: number, strategy: StrategyConfig) => void;
  onRemove: (index: number) => void;
}

export default function PythonStrategyCard({ strategy, index, catalog, onChange, onRemove }: Props) {
  const selected = catalog.find((row) => row.strategy_id === strategy.python_strategy_id);
  const update = useCallback(
    (field: keyof StrategyConfig, value: unknown) => onChange(index, { ...strategy, [field]: value }),
    [index, onChange, strategy],
  );
  const choose = (strategyId: string) => {
    const contract = catalog.find((row) => row.strategy_id === strategyId);
    const parameters = Object.fromEntries(
      Object.entries(contract?.parameter_schema ?? {}).map(([name, declaration]) => [name, declaration.default]),
    );
    onChange(index, { ...strategy, python_strategy_id: strategyId, python_parameters: parameters });
  };
  const setParameter = (name: string, raw: string) => {
    const declaration = selected?.parameter_schema[name];
    let value: unknown = raw;
    if (declaration?.type === "int") value = Number.parseInt(raw, 10);
    if (declaration?.type === "float") value = Number.parseFloat(raw);
    if (declaration?.type === "bool") value = raw === "true";
    update("python_parameters", { ...(strategy.python_parameters ?? {}), [name]: value });
  };

  return (
    <div className="border border-indigo-800/70 rounded bg-slate-900/50 p-3" data-testid={`python-card-${index}`}>
      <div className="flex items-center gap-2 mb-2">
        <input aria-label="Strategy name" value={strategy.name} onChange={(e) => update("name", e.target.value)} className="flex-1 bg-slate-800 rounded px-2 py-1 text-tiny border border-slate-700" />
        <select aria-label="Registered Python strategy" value={strategy.python_strategy_id ?? ""} onChange={(e) => choose(e.target.value)} className="bg-slate-800 rounded px-2 py-1 text-mini border border-slate-700">
          <option value="" disabled>Select registered strategy</option>
          {catalog.map((row) => <option key={row.strategy_id} value={row.strategy_id}>{row.strategy_id}</option>)}
        </select>
        <button onClick={() => onRemove(index)} aria-label="Remove strategy" className="text-slate-500 hover:text-red-400"><X size={12} /></button>
      </div>
      {selected && (
        <>
          <div className="grid grid-cols-2 gap-2">
            {Object.entries(selected.parameter_schema).map(([name, declaration]) => (
              <label key={name} className="text-mini text-slate-500">{name}
                <input aria-label={`Python parameter ${name}`} type={declaration.type === "str" ? "text" : "number"} value={String(strategy.python_parameters?.[name] ?? declaration.default)} min={declaration.minimum ?? undefined} max={declaration.maximum ?? undefined} onChange={(e) => setParameter(name, e.target.value)} className="block w-full bg-slate-800 rounded px-2 py-1 text-slate-300 border border-slate-700" />
              </label>
            ))}
          </div>
          <div className="mt-2 text-mini text-slate-500">
            Trusted local, unsandboxed · {selected.signal_timing} → {selected.decision_timing} · warmup {selected.warmup_bars} bars · live unsupported
          </div>
        </>
      )}
      <div className="flex gap-2 mt-2">
        <label className="text-mini text-slate-500">Max positions <input aria-label="Max positions" type="number" value={strategy.max_positions} onChange={(e) => update("max_positions", Number(e.target.value))} className="w-16 bg-slate-800 rounded px-2 py-1 border border-slate-700" /></label>
        <label className="text-mini text-slate-500">
          Quantity
          {strategy.qty_type === "percent" && (
            <span className="ml-1 text-slate-500" title="Percent quantities are stored as decimal fractions">
              ({strategy.quantity} = {strategy.quantity * 100}% of equity)
            </span>
          )}
          <input aria-label="Quantity" type="number" step="0.01" value={strategy.quantity} onChange={(e) => update("quantity", Number(e.target.value))} className="w-20 bg-slate-800 rounded px-2 py-1 border border-slate-700" />
        </label>
      </div>
    </div>
  );
}
