import { useMemo } from "react";
import { Plot } from "@/plotly";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";

interface Props {
  values: number[];
  originalValue: number;
  originalPercentile: number;
  metricName: string;
  format: (v: number) => string;
}

export default function MCHistogramChart({
  values, originalValue, originalPercentile, metricName, format,
}: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);

  const traces = useMemo(() => {
    if (!values.length) return [];
    return [
      {
        x: values,
        type: "histogram" as const,
        marker: { color: `${tokens.accent}99` },
        nbinsx: 40,
        name: "Distribution",
        showlegend: false,
      },
      {
        x: [originalValue, originalValue],
        y: [0, values.length / 5],
        type: "scatter" as const,
        mode: "lines" as const,
        name: "Original",
        line: { color: tokens.negative, width: 2, dash: "dash" as const },
      },
    ];
  }, [values, originalValue, tokens]);

  if (!values.length) return null;

  return (
    <div className="flex flex-col items-center" data-enlarge-root>
      <span className="text-tiny font-medium text-slate-300 mb-1">{metricName}</span>
      <ChartPanel
        filename={`mc-${metricName.toLowerCase().replace(/[^a-z0-9]+/g, "-")}`}
        className="h-[140px] w-full"
        data={() => ({ headers: [metricName], rows: values.map((v) => [v]) })}
      >
        <Plot
          data={traces}
          layout={buildChartLayout(theme, {
            font: { color: tokens.textMuted, size: 9 },
            margin: { l: 35, r: 10, t: 5, b: 25 },
            yaxis: { showticklabels: false },
            showlegend: false,
            bargap: 0.05,
          })}
          config={{ responsive: true, displayModeBar: false }}
          style={{ width: "100%", height: "100%" }}
        />
      </ChartPanel>
      <div className="text-mini text-slate-400 mt-1">
        Original: {format(originalValue)} | Rank: <span className="font-medium text-slate-200">{originalPercentile}th %ile</span>
      </div>
    </div>
  );
}
