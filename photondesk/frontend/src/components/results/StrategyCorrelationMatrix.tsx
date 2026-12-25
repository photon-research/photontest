import { useMemo } from "react";
import { fixed } from "@/utils/metricFormat";
import { correlationMatrix } from "@/utils/strategyStats";
import { divergingBg } from "@/utils/gradient";

interface Props {
  /** Aligned returns, keyed by strategy name. */
  returnsByName: Record<string, (number | null)[]>;
  /** A cell click names its pair (the diagonal is not a pair). */
  onPick?: (a: string, b: string) => void;
  /** The pair to mark. */
  selected?: [string, string] | null;
  /** What the table is, for a screen reader. */
  label?: string;
}

// L12 — non-color-only encoding. A sign glyph mirrors the diverging hue so the
// correlation direction (and rough strength via doubling) is readable without
// color. Glyph is decorative (aria-hidden); the direction word is in the cell's
// aria-label for assistive tech.
function correlationGlyph(value: number): string {
  if (value >= 0.5) return "++";
  if (value > 0.1) return "+";
  if (value <= -0.5) return "−−";
  if (value < -0.1) return "−";
  return "·";
}

function correlationDirection(value: number): string {
  if (value > 0.1) return "positive";
  if (value < -0.1) return "negative";
  return "near zero";
}

export default function StrategyCorrelationMatrix({ returnsByName, onPick, selected, label = "Strategy correlation matrix" }: Props) {
  const { names, matrix } = useMemo(
    () => correlationMatrix(returnsByName),
    [returnsByName],
  );

  if (names.length < 2) {
    return (
      <div className="flex items-center justify-center py-4 text-tiny text-slate-500">
        Need at least two strategies for a correlation matrix
      </div>
    );
  }

  return (
    <div className="overflow-auto" data-testid="correlation-matrix">
      <table className="text-tiny border-collapse" aria-label={label}>
        <thead>
          <tr className="bg-slate-900/80 border-b-2 border-slate-600">
            <th scope="col" className="px-3 py-2 text-left font-semibold text-slate-300 text-tiny tracking-wide uppercase border-r border-slate-700/60">
              Correlation
            </th>
            {names.map((name) => (
              <th
                key={name}
                scope="col"
                className="px-3 py-2 text-right font-semibold text-slate-300 text-tiny tracking-wide border-r border-slate-700/60 last:border-r-0 whitespace-nowrap"
              >
                {name}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((rowName, i) => (
            <tr key={rowName} className="border-b border-slate-700/50">
              <td className="px-3 py-2 text-slate-200 font-medium border-r border-slate-700/60 whitespace-nowrap">
                {rowName}
              </td>
              {names.map((colName, j) => {
                const value = matrix[i][j];
                const pickable = !!onPick && i !== j;
                const marked = !!selected && i !== j && selected.includes(rowName) && selected.includes(colName);
                return (
                  <td
                    key={colName}
                    data-pair={pickable ? `${rowName}|${colName}` : undefined}
                    onClick={pickable ? () => onPick!(rowName, colName) : undefined}
                    className={`px-3 py-2 text-right font-mono text-slate-200 border-r border-slate-700/40 last:border-r-0 ${pickable ? "cursor-pointer hover:outline hover:outline-1 hover:outline-indigo-400" : ""} ${marked ? "outline outline-2 outline-indigo-400" : ""}`}
                    style={{ backgroundColor: divergingBg(value) }}
                    aria-label={`${rowName} vs ${colName}: ${fixed(value, 2)} (${correlationDirection(value)})`}
                  >
                    <span className="inline-flex items-center justify-end gap-1">
                      <span
                        data-testid="corr-glyph"
                        aria-hidden="true"
                        className="text-nano leading-none text-slate-400/80 select-none"
                      >
                        {correlationGlyph(value)}
                      </span>
                      <span>{fixed(value, 2)}</span>
                    </span>
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
