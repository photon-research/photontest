interface Props {
  efficiencyRatios: Record<string, number> | null;
}

const METRIC_LABELS: Record<string, string> = {
  sharpe: "Sharpe",
  cagr: "Per year",
  max_dd: "Max DD",
};

function barColor(ratio: number): string {
  if (ratio >= 0.85) return "bg-green-500";
  if (ratio >= 0.60) return "bg-yellow-500";
  return "bg-red-500";
}

function interpretation(ratios: Record<string, number>): string {
  if (Object.keys(ratios).length === 0) return "No comparable efficiency metrics are available.";
  const avg = Object.values(ratios).reduce((a, b) => a + b, 0) / Object.values(ratios).length;
  if (avg >= 0.85) return "Limited degradation in this fixed-parameter rolling test.";
  if (avg >= 0.60) return "Moderate degradation in this fixed-parameter rolling test.";
  return "Significant degradation in this fixed-parameter rolling test.";
}

export default function WFEfficiencyCard({ efficiencyRatios }: Props) {
  if (!efficiencyRatios) return null;

  return (
    <div className="border border-slate-800 rounded-lg p-3 bg-slate-900/50">
      <h4 className="text-tiny font-semibold text-slate-300 mb-0.5">OOS Efficiency (vs. Full Sample)</h4>
      <p className="text-mini text-slate-500 mb-2">Descriptive ratio of rolling OOS metric to full-sample metric. This is not an overfitting verdict and does not re-optimise parameters.</p>
      <div className="space-y-2">
        {Object.entries(efficiencyRatios).map(([metric, ratio]) => (
          <div key={metric} className="flex items-center gap-2 text-tiny">
            <span className="w-14 text-slate-400">{METRIC_LABELS[metric] ?? metric}</span>
            <span className="w-10 text-right text-slate-300">{ratio.toFixed(2)}</span>
            <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
              <div
                className={`h-full rounded-full ${barColor(ratio)}`}
                style={{ width: `${Math.min(ratio * 100, 100)}%` }}
              />
            </div>
            <span className="w-10 text-right text-slate-500">{Math.round(ratio * 100)}%</span>
          </div>
        ))}
      </div>
      <p className="text-mini text-slate-500 mt-2">{interpretation(efficiencyRatios)}</p>
    </div>
  );
}
