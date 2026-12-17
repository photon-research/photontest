// frontend/src/components/session/ProbeResults.tsx
//
// X25: one-click Probe / dry-run results. Shows the entry-signal match-rate for
// each strategy BEFORE a full backtest, so the user can spot a condition that
// would fire 0 bars (= 0 trades) without paying for a whole run. Rendered as a
// dismissible banner under the editor toolbar (next to the Run/Probe buttons).
import { AlertTriangle, Info, X } from "lucide-react";
import type { ProbeResult } from "@/types/run";

interface Props {
  result: ProbeResult;
  onClose: () => void;
}

function pct(rate: number): string {
  return `${(rate * 100).toFixed(1)}%`;
}

export default function ProbeResults({ result, onClose }: Props) {
  return (
    <div className="px-3 py-2 border-b border-slate-800 bg-slate-900/60">
      <div className="flex items-center justify-between mb-1">
        <div className="flex items-center gap-1.5 text-tiny font-semibold text-slate-300">
          <Info size={12} aria-hidden="true" />
          Signal probe
          <span className="font-normal text-slate-500">
            ({result.data_source}
            {result.strategies.some((s) => s.sampled) ? `, last ${result.max_dates} dates` : ""})
          </span>
        </div>
        <button
          type="button"
          onClick={onClose}
          aria-label="Dismiss probe results"
          className="text-slate-500 hover:text-slate-300 cursor-pointer"
        >
          <X size={13} aria-hidden="true" />
        </button>
      </div>

      {result.error ? (
        <p className="text-tiny text-negative">{result.error}</p>
      ) : result.strategies.length === 0 ? (
        <p className="text-tiny text-slate-500">No strategies to probe.</p>
      ) : (
        <ul className="space-y-1">
          {result.strategies.map((s, i) => {
            const zero = !s.error && s.total_bars > 0 && s.entry_matches === 0;
            return (
              <li
                key={i}
                className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-tiny"
              >
                <span className="font-medium text-slate-200">{s.name}</span>
                <code className="text-mini text-slate-400 bg-slate-950/50 rounded px-1 py-0.5">
                  {s.entry_setup}
                </code>
                {s.error ? (
                  <span className="text-negative">probe failed: {s.error}</span>
                ) : zero ? (
                  <span className="flex items-center gap-1 text-amber-400">
                    <AlertTriangle size={11} aria-hidden="true" />0 entry matches in{" "}
                    {s.total_bars.toLocaleString()} bars — likely 0 trades. Loosen the condition or
                    check indicator names.
                  </span>
                ) : (
                  <span className="text-slate-300">
                    <span className="font-semibold text-positive">{pct(s.match_rate)}</span> match
                    rate · {s.entry_matches.toLocaleString()} /{" "}
                    {s.total_bars.toLocaleString()} bars · {s.symbols_with_matches}/
                    {s.total_symbols} symbols fired
                  </span>
                )}
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}
