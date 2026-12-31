// frontend/src/components/live/EquityChart.tsx
import { useEffect, useState, useMemo } from "react";
import { Plot } from "@/plotly";
import * as api from "@/api/live";
import type { EquitySnapshot } from "@/types/live";
import { useThemeStore } from "@/stores/themeStore";
import { buildChartLayout, tokensFor } from "@/constants/tokens";
import ChartPanel from "@/components/common/ChartPanel";

interface Props {
  deploymentId: string;
  pollIntervalMs?: number;
  /** What the curve is. */
  says?: string;
}

const DEFAULT_POLL_MS = 300_000; // the daemon keeps at most one point an hour

export default function EquityChart({ deploymentId, pollIntervalMs = DEFAULT_POLL_MS,
  says = "Account value, as reported by the broker. Deposits and withdrawals are part of it." }: Props) {
  const theme = useThemeStore((s) => s.theme);
  const tokens = tokensFor(theme);
  const [snapshots, setSnapshots] = useState<EquitySnapshot[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = () => {
      api.getDeploymentEquity(deploymentId)
        .then((data) => {
          setSnapshots(data);
          setError(null);
        })
        .catch((err: unknown) => {
          const msg = err instanceof Error ? err.message : "Failed to load equity data";
          setError(msg);
        });
    };

    load();
    const timerId = setInterval(load, pollIntervalMs);
    return () => clearInterval(timerId);
  }, [deploymentId, pollIntervalMs]);

  const traces = useMemo(() => {
    if (snapshots.length === 0) return [];
    return [{
      x: snapshots.map((s) => s.snapshot_ts),
      y: snapshots.map((s) => s.equity),
      type: "scatter" as const,
      mode: "lines+markers" as const,
      name: "Account value, as reported by the broker",
      line: { color: tokens.accent, width: 1.5 },
    }];
  }, [snapshots, tokens]);

  if (error) {
    return <div className="text-mini text-red-400 py-2">Error loading equity: {error}</div>;
  }

  if (snapshots.length === 0) {
    return <div className="text-mini text-slate-500 py-2">No equity data</div>;
  }

  if (snapshots.length === 1) return <div className="text-tiny text-slate-400">The chart of its worth starts with its second day.</div>;

  return (
    <>
    <div className="text-tiny text-slate-400">{says}</div>
    <ChartPanel
      filename={`live-equity-${deploymentId}`}
      className="h-[160px]"
      data={() => ({ headers: ["timestamp", "equity"], rows: snapshots.map((s) => [s.snapshot_ts, s.equity]) })}
    >
      <Plot
        data={traces}
        layout={buildChartLayout(theme, {
          font: { color: tokens.textMuted, size: 10 },
          margin: { l: 50, r: 10, t: 5, b: 25 },
          showlegend: false,
        })}
        config={{ responsive: true, displayModeBar: false }}
        style={{ width: "100%", height: "100%" }}
      />
    </ChartPanel>
    </>
  );
}
