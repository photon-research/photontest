// Checkbox list of runs feeding a workbench scope. Used by the global run
// browser and by a portfolio's Runs sub-tab.

import { useState, type ReactNode } from "react";
import { fixed } from "@/utils/metricFormat";
import { ChevronDown, ChevronRight, History, Star, X, Eye } from "lucide-react";
import { distinctRunColors, getScope, MAX_COMPARE_RUNS, useCompareStore } from "@/stores/compareStore";
import { paletteFor } from "@/constants/seriesPalette";
import { useSettingsStore } from "@/stores/settingsStore";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { relativeTime } from "@/utils/relativeTime";

export interface RunListEntry {
  runId: string;
  sessionId: string;
  runNumber: number;
  status: string;
  label?: string | null;
  sharpe?: number | null;
  cagr?: number | null;
  maxDd?: number | null;
  trades?: number | null;
  /** Run start (ISO), shown as its age. */
  createdAt?: string;
  /** The portfolio's pinned baseline run. */
  isBaseline?: boolean;
  /** Submitted by an external agent. */
  fromAgent?: boolean;
  /** The run shows days its script has set aside. */
  daysAside?: boolean;
  /** What later versions corrected that this run uses. */
  corrected?: string;
  favorite?: boolean;
  /** Shown before the run number when the list spans portfolios. */
  sessionName?: string;
  /** A sweep or optimization run: listed behind one row for its batch. */
  batch?: RunBatch;
}

export interface RunBatch {
  kind: "sweep" | "optimization";
  id: string;
}

export function runBatch(run: { sweep_id?: string | null; optimization_id?: string | null }): RunBatch | undefined {
  if (run.sweep_id) return { kind: "sweep", id: run.sweep_id };
  if (run.optimization_id) return { kind: "optimization", id: run.optimization_id };
  return undefined;
}

/** Open a sweep's results or an optimization's workspace (AppShell listens). */
export function openBatch(sessionId: string, batch: RunBatch) {
  window.dispatchEvent(
    batch.kind === "sweep"
      ? new CustomEvent("photondesk:open-sweep", { detail: { sessionId, sweepId: batch.id } })
      : new CustomEvent("photondesk:open-optimize", { detail: { sessionId, optimizationId: batch.id } }),
  );
}

type Row =
  | { type: "run"; entry: RunListEntry }
  | { type: "batch"; key: string; batch: RunBatch; sessionId: string; entries: RunListEntry[] };

/** Runs in order, with each batch's runs gathered at its first run's place. */
function groupRows(entries: RunListEntry[]): Row[] {
  const rows: Row[] = [];
  const batches = new Map<string, Extract<Row, { type: "batch" }>>();
  for (const entry of entries) {
    if (!entry.batch) {
      rows.push({ type: "run", entry });
      continue;
    }
    const key = `${entry.batch.kind}:${entry.batch.id}`;
    const existing = batches.get(key);
    if (existing) {
      existing.entries.push(entry);
    } else {
      const row = { type: "batch" as const, key, batch: entry.batch, sessionId: entry.sessionId, entries: [entry] };
      batches.set(key, row);
      rows.push(row);
    }
  }
  return rows;
}

interface Props {
  scope: string;
  entries: RunListEntry[];
  onToggleFavorite?: (entry: RunListEntry) => void;
  onOpen?: (entry: RunListEntry) => void;
  onDelete?: (entry: RunListEntry) => void;
  ariaLabel: string;
  /** Second line with the yearly return, the worst fall, Sharpe, trades and age. */
  showMetrics?: boolean;
  /** Extra per-run actions, shown on hover or focus. */
  renderActions?: (entry: RunListEntry) => ReactNode;
}

export default function RunList({ scope, entries, onToggleFavorite, onOpen, onDelete, ariaLabel, showMetrics, renderActions }: Props) {
  const registry = useMetricRegistry();
  const selected = useCompareStore((s) => getScope(s, scope).runs);
  const runColors = useCompareStore((s) => s.runColors);
  const toggleRun = useCompareStore((s) => s.toggleRun);
  const palette = paletteFor(useSettingsStore((s) => s.colorBlindSafe));
  const [limitHit, setLimitHit] = useState(false);
  const [expanded, setExpanded] = useState<Set<string>>(new Set());
  const selectedIds = new Set(selected.map((r) => r.runId));
  const colors = distinctRunColors(runColors, selected.map((r) => r.runId), palette);

  if (entries.length === 0) {
    return <div className="px-3 py-2 text-mini text-slate-500">No runs</div>;
  }

  return (
    <div>
      {limitHit && (
        <div className="px-3 py-1 text-mini text-amber-400">Up to {MAX_COMPARE_RUNS} runs in one table.</div>
      )}
      <ul aria-label={ariaLabel} className="py-0.5">
        {groupRows(entries).map((row) => {
          if (row.type === "run") return renderRun(row.entry);
          const open = expanded.has(row.key);
          const name = `${row.batch.kind === "sweep" ? "Sweep" : "Optimization"} ${row.batch.id.slice(0, 6)}`;
          const toggle = () =>
            setExpanded((current) => {
              const next = new Set(current);
              if (next.has(row.key)) next.delete(row.key);
              else next.add(row.key);
              return next;
            });
          return (
            <li key={row.key} data-batch-id={row.batch.id} className="text-tiny">
              <div className="flex items-center gap-1.5 px-3 py-0.5 hover:bg-slate-800/50">
                <button
                  type="button"
                  onClick={toggle}
                  aria-expanded={open}
                  aria-label={`${open ? "Hide" : "Show"} the runs of ${name}`}
                  className="flex min-w-0 flex-1 items-center gap-1 text-left text-slate-300 cursor-pointer"
                >
                  {open ? <ChevronDown size={11} aria-hidden="true" /> : <ChevronRight size={11} aria-hidden="true" />}
                  <span className="truncate">
                    {row.entries[0].sessionName && <span>{row.entries[0].sessionName} </span>}
                    {name}
                  </span>
                  <span className="font-mono text-mini text-slate-500">{row.entries.length} runs</span>
                </button>
                <button
                  type="button"
                  onClick={() => openBatch(row.sessionId, row.batch)}
                  aria-label={`Open the results of ${name}`}
                  className="text-mini text-indigo-300 hover:text-indigo-200 cursor-pointer"
                >
                  Open results
                </button>
              </div>
              {open && <ul className="pl-3">{row.entries.map((entry) => renderRun(entry))}</ul>}
            </li>
          );
        })}
      </ul>
    </div>
  );

  function renderRun(entry: RunListEntry) {
    const isSelected = selectedIds.has(entry.runId);
    const completed = entry.status === "completed";
    return (
      <li
        key={entry.runId}
        data-run-id={entry.runId}
        className="group px-3 py-0.5 text-tiny hover:bg-slate-800/50 focus-within:bg-slate-800/50"
        onDoubleClick={onOpen ? () => onOpen(entry) : undefined}
      >
        <div className="flex items-center gap-1.5">
        <input
          type="checkbox"
          disabled={!completed}
          checked={isSelected}
          aria-label={`Compare ${entry.sessionName ? `${entry.sessionName} ` : ""}run ${entry.runNumber}`}
          onChange={() => {
            const ok = toggleRun(scope, { sessionId: entry.sessionId, runId: entry.runId });
            setLimitHit(!ok);
          }}
          className="cursor-pointer"
        />
        <span
          aria-hidden="true"
          className="inline-block h-2 w-2 rounded-full flex-shrink-0"
          style={isSelected ? { backgroundColor: colors.get(entry.runId) } : { border: "1px solid rgb(71 85 105 / 0.6)" }}
        />
        <span className="min-w-0 flex-1 truncate font-mono" title={entry.label ?? undefined}>
          {entry.sessionName && <span className="font-sans text-slate-300">{entry.sessionName} </span>}
          <span className="text-slate-400">#{entry.runNumber}</span>
          {entry.label && <span className="text-indigo-300"> {entry.label}</span>}
          {!completed && <span className="ml-1 font-sans text-mini text-slate-500">{entry.status}</span>}
        </span>
        {entry.fromAgent && (
          <span
            className="rounded border border-sky-500/60 px-1 font-sans text-micro text-sky-300"
            title="An external agent ran this"
            data-testid="run-agent-badge"
          >
            Agent
          </span>
        )}
        {entry.corrected && <History size={11} className="flex-shrink-0 text-amber-300" role="img" aria-label="Corrected since: open the run"><title>{`Corrected since. ${entry.corrected}`}</title></History>}
        {entry.daysAside && <Eye size={11} className="flex-shrink-0 text-slate-400" role="img" aria-label="Already viewed: this run shows days set aside"><title>Already viewed: this run shows days set aside</title></Eye>}
        {entry.isBaseline && (
          <span
            className="rounded border border-amber-500/60 px-1 font-sans text-micro text-amber-300"
            title="Pinned baseline: other runs of this portfolio show their change against it"
            data-testid="run-baseline-badge"
          >
            Baseline
          </span>
        )}
        {entry.sharpe != null && !showMetrics && (
          <span className="font-mono text-mini text-slate-500" title="Sharpe">{fixed(entry.sharpe, 2)}</span>
        )}
        {renderActions && (
          <span className="flex items-center gap-1 opacity-0 group-hover:opacity-100 group-focus-within:opacity-100">
            {renderActions(entry)}
          </span>
        )}
        {onToggleFavorite && (
          <button
            type="button"
            onClick={() => onToggleFavorite(entry)}
            aria-pressed={entry.favorite ?? false}
            aria-label={`${entry.favorite ? "Remove from" : "Add to"} shortlist`}
            className={`cursor-pointer ${entry.favorite ? "text-amber-400" : "text-slate-700 opacity-0 group-hover:opacity-100 hover:text-amber-400"}`}
          >
            <Star size={11} fill={entry.favorite ? "currentColor" : "none"} aria-hidden="true" />
          </button>
        )}
        {onDelete && (
          <button
            type="button"
            onClick={() => onDelete(entry)}
            aria-label={`Delete run ${entry.runNumber}`}
            title="Delete run"
            className="text-slate-700 opacity-0 group-hover:opacity-100 hover:text-red-400 cursor-pointer"
          >
            <X size={11} aria-hidden="true" />
          </button>
        )}
        </div>
        {showMetrics && completed && (
          <div className="pl-[30px] truncate whitespace-nowrap font-mono text-mini text-slate-500" data-testid="run-metrics">
            {(["CAGR", "MaxDD", "Sharpe"] as const).map((key, i) => {
              const value = key === "Sharpe" ? entry.sharpe : key === "CAGR" ? entry.cagr : entry.maxDd;
              const meta = metricMeta(registry, key);
              return (
                <span key={key} title={meta.label}>
                  {i > 0 && <span className="text-slate-700"> · </span>}
                  <span className="text-slate-500">{key === "MaxDD" ? "fall" : key === "Sharpe" ? "S" : "year"} </span>
                  {value == null ? "—" : meta.format(value)}
                </span>
              );
            })}
            {entry.trades != null && (
              <span title="Trades">
                <span className="text-slate-700"> · </span>
                {entry.trades.toLocaleString()} <span className="text-slate-500">tr</span>
              </span>
            )}
            {entry.createdAt && (
              <span title={new Date(entry.createdAt).toLocaleString()} className="font-sans">
                <span className="text-slate-700"> · </span>
                {relativeTime(entry.createdAt)}
              </span>
            )}
          </div>
        )}
      </li>
    );
  }
}
