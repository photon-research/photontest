// frontend/src/components/results/DrawdownStatsTable.tsx
//
// X8: quantified drawdown / underwater stats. Turns the equity curve's
// underwater profile (computed once, framework-free, in utils/normalize.ts)
// into a readable summary + a worst-episodes table: worst depth, longest
// drawdown, longest time-to-recovery, total time-in-drawdown, and the deepest
// peak→trough→recovery episodes with their dates and bar spans. The episodes are
// numbered worst first, as on the equity chart.

import { useMemo, useState } from "react";
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import type { DrawdownEpisode, DrawdownStats } from "@/utils/normalize";

interface Props {
  stats: DrawdownStats | null;
  /** Click or Enter on an episode, by its number. */
  onPick?: (number: number) => void;
}

const fmtPct = (v: number): string => `${v.toFixed(2)}%`;
const fmtBars = (v: number): string => `${v} bar${v === 1 ? "" : "s"}`;

interface EpisodeRow extends DrawdownEpisode {
  rowKey: string;
  number: number;
}

function dateColumn(key: string, label: string, text: (ep: EpisodeRow) => string): DataColumn<EpisodeRow> {
  return { key, label, align: "left", text, render: (ep) => <span className="text-slate-400">{text(ep)}</span> };
}

const EPISODE_COLUMNS: DataColumn<EpisodeRow>[] = [
  { key: "number", label: "#", align: "left", value: (ep) => ep.number, text: (ep) => String(ep.number), numFmt: "0" },
  {
    key: "depth",
    label: "Depth",
    value: (ep) => ep.depthPct,
    text: (ep) => fmtPct(ep.depthPct),
    render: (ep) => <span className="text-red-400">{fmtPct(ep.depthPct)}</span>,
    numFmt: '0.00"%"',
  },
  dateColumn("peak", "Peak", (ep) => ep.peakDate || "—"),
  dateColumn("trough", "Trough", (ep) => ep.troughDate || "—"),
  dateColumn("recovery", "Recovery", (ep) => (ep.recovered ? ep.recoveryDate || "—" : "—")),
  {
    key: "length",
    label: "Length",
    value: (ep) => ep.lengthBars,
    text: (ep) => `${ep.lengthBars}${ep.recovered ? "" : "+"}`,
    render: (ep) => (
      <>
        {ep.lengthBars}
        {!ep.recovered && <span className="text-slate-500">+</span>}
      </>
    ),
    numFmt: "0",
  },
  {
    key: "toRecover",
    label: "To Recover",
    value: (ep) => (ep.recovered ? ep.recoveryBars : null),
    text: (ep) => (ep.recovered ? String(ep.recoveryBars) : "—"),
    numFmt: "0",
  },
];

interface Summary {
  testid: string;
  label: string;
  value: string;
  /** Plain-English explanation, surfaced as a tooltip / aria-label. */
  desc: string;
}

export default function DrawdownStatsTable({ stats, onPick }: Props) {
  const [focusedKey, setFocusedKey] = useState<string | null>(null);
  const episodes = useMemo<EpisodeRow[]>(
    () => (stats?.episodes ?? []).map((ep, i) => ({ ...ep, number: i + 1, rowKey: `${ep.peakIdx}-${ep.troughIdx}-${i}` })),
    [stats],
  );

  if (!stats || episodes.length === 0) {
    return (
      <div
        data-testid="drawdown-stats-table"
        className="flex items-center justify-center py-4 text-tiny text-slate-500"
      >
        No drawdown — the equity curve never fell below its running peak.
      </div>
    );
  }

  const summaries: Summary[] = [
    {
      testid: "dd-max-drawdown",
      label: "Worst Drawdown",
      value: fmtPct(stats.maxDrawdownPct),
      desc: "Deepest peak-to-trough decline over the whole series.",
    },
    {
      testid: "dd-longest",
      label: "Longest Drawdown",
      value: fmtBars(stats.longestDrawdownBars),
      desc: "Longest single underwater span (peak to recovery, or to series end if never recovered).",
    },
    {
      testid: "dd-time-to-recovery",
      label: "Max Time to Recovery",
      value: stats.maxTimeToRecoveryBars > 0 ? fmtBars(stats.maxTimeToRecoveryBars) : "—",
      desc: "Longest peak-to-recovery span among drawdowns that actually recovered.",
    },
    {
      testid: "dd-time-in-drawdown",
      label: "Time in Drawdown",
      value: `${stats.timeInDrawdownBars} / ${stats.totalBars} (${stats.timeInDrawdownPct.toFixed(1)}%)`,
      desc: "Bars spent below the running peak, as a count and share of the series.",
    },
  ];

  return (
    <div className="px-3 py-2" data-testid="drawdown-stats-table">
      <div className="text-mini font-semibold uppercase tracking-wider text-slate-400 mb-1.5">
        Drawdown / Underwater
      </div>

      {/* Summary stat cards */}
      <div className="grid grid-cols-2 md:grid-cols-4 gap-2 mb-2">
        {summaries.map((s) => (
          <div
            key={s.testid}
            title={`${s.label} — ${s.desc}`}
            aria-label={`${s.label} — ${s.desc}`}
            className="rounded-md border border-slate-800 bg-slate-900/40 px-3 py-1.5"
          >
            <div className="text-mini text-slate-500 whitespace-nowrap">{s.label}</div>
            <div
              data-testid={s.testid}
              className="text-cozy font-mono font-medium text-slate-200 whitespace-nowrap"
            >
              {s.value}
            </div>
          </div>
        ))}
      </div>

      {/* Worst episodes */}
      <div className="rounded-md border border-slate-800 bg-slate-900/40 overflow-hidden">
        <div className="px-3 py-1.5 text-mini font-semibold uppercase tracking-wider text-slate-400 bg-slate-900/80 border-b border-slate-800">
          Worst Episodes
          {onPick && <span className="ml-2 font-normal normal-case tracking-normal text-slate-500">Click a row to see its dates on the chart</span>}
        </div>
        <DataTable
          columns={EPISODE_COLUMNS}
          rows={episodes}
          rowKey={(ep) => ep.rowKey}
          ariaLabel="Worst drawdown episodes"
          focusedKey={focusedKey}
          onFocusChange={setFocusedKey}
          onRowClick={onPick && ((ep) => onPick(ep.number))}
          onRowKeyDown={(ep, event) => { if (event.key === "Enter") onPick?.(ep.number); }}
          rowClassName={() => (onPick ? "cursor-pointer" : "")}
        />
      </div>
    </div>
  );
}
