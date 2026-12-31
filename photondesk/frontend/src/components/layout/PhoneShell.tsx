// Phone layout (G7, under 768 px): one view at a time and a bottom bar
// Scripts / Edit / Results / Runs, and Live in a copy with the live part: pick a workspace and a script, edit, save
// and Test an RTS script (with the live check), and read a run's results as
// one scrolling page that opens on the key numbers.
// Other script formats are read-only here. Touch targets are at least 40 px;
// nothing needs hover.

import { lazy, Suspense, useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { ChartLine, FileCode, FolderOpen, History, Zap } from "lucide-react";
import { getSession, updateSessionSource } from "@/api/sessions";
import { listRecentRuns, listRuns, startRun } from "@/api/runs";
import { useRunProgress } from "@/hooks/useRunProgress";
import { useShownRun } from "@/hooks/useShownRun";
import { getRunCached } from "@/stores/runCache";
import { useAgentFollowStore } from "@/stores/agentFollowStore";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import { metricMeta, useMetricRegistry } from "@/utils/metricRegistry";
import { ALL_PERIOD, periodFromUrl, periodToUrl, resolveWindow, type ResultPeriod } from "@/utils/resultPeriod";
import { readUrlView, writeUrlView } from "@/utils/urlView";
import BenchmarkPicker from "@/components/results/BenchmarkPicker";
import CompareFile from "@/components/results/CompareFile";
import OverviewTab from "@/components/results/OverviewTab";
import HonestyLine from "@/components/results/HonestyLine";
import ExposureChart from "@/components/results/ExposureChart";
import ReturnSpread from "@/components/results/ReturnSpread";
import PeriodBar from "@/components/results/PeriodBar";
import { KeyStrip } from "@/components/results/StatCards";
import PhoneScriptEditor from "./PhoneScriptEditor";
import { parseLiveLink } from "@/components/live/liveLink";
import { FollowSwitch } from "@/components/agent/AgentConnectDialog";
import type { SessionSummary, Session } from "@/types/session";
import { TERMINAL_RUN_STATUSES, type RunListItem, type RunResult, type RunSummary } from "@/types/run";
import { UNTITLED_SCRIPT } from "@/constants/words";

const LiveDashboard = lazy(() => import("@/components/live/LiveDashboard"));

export type PhoneView = "files" | "script" | "results" | "runs" | "live";

interface Props {
  sessions: SessionSummary[];
  loading: boolean;
  activeSessionId: string | null;
  onSelectSession: (sessionId: string) => void;
  /** The workspace picker above the script list (all three or none). */
  workspaceNames?: string[];
  activeWorkspace?: number;
  onWorkspaceChange?: (index: number) => void;
  /** This copy has the live part. */
  hasLive?: boolean;
}

/** A Test started on the phone, followed until it ends. */
interface PhoneTest {
  sessionId: string;
  runId: string;
}

const TABS: { id: PhoneView; label: string; icon: ReactNode }[] = [
  { id: "files", label: "Scripts", icon: <FolderOpen size={20} aria-hidden="true" /> },
  { id: "script", label: "Edit", icon: <FileCode size={20} aria-hidden="true" /> },
  { id: "results", label: "Results", icon: <ChartLine size={20} aria-hidden="true" /> },
  { id: "runs", label: "Runs", icon: <History size={20} aria-hidden="true" /> },
  { id: "live", label: "Live", icon: <Zap size={20} aria-hidden="true" /> },
];

const row = "flex min-h-[48px] w-full items-center gap-2 border-b border-slate-800 px-4 py-2 text-left active:bg-slate-800 cursor-pointer";
const age = (iso: string) => iso.slice(0, 16).replace("T", " ");

function Empty({ children }: { children: ReactNode }) {
  return <p className="px-4 py-8 text-center text-tiny text-slate-400">{children}</p>;
}

function Files({ sessions, loading, activeSessionId, onPick }: {
  sessions: SessionSummary[]; loading: boolean; activeSessionId: string | null; onPick: (id: string) => void;
}) {
  if (loading && sessions.length === 0) return <Empty>Loading scripts…</Empty>;
  if (sessions.length === 0) return <Empty>No scripts in this workspace yet.</Empty>;
  return (
    <ul aria-label="Scripts">
      {sessions.map((s) => (
        <li key={s.id}>
          <button type="button" className={`${row} ${s.id === activeSessionId ? "bg-slate-900" : ""}`} onClick={() => onPick(s.id)}>
            <span className="min-w-0 flex-1 truncate text-cozy text-slate-200">{s.name ?? UNTITLED_SCRIPT}</span>
            <span className="text-mini text-slate-500">{s.run_count} runs</span>
          </button>
        </li>
      ))}
    </ul>
  );
}

function Script({ sessionId, onTest, testing }: {
  sessionId: string | null; onTest: (session: Session, text: string) => void; testing: boolean;
}) {
  const [session, setSession] = useState<Session | null>(null);
  useEffect(() => {
    setSession(null);
    if (!sessionId) return;
    let live = true;
    getSession(sessionId).then((s) => { if (live) setSession(s); }).catch(() => {});
    return () => { live = false; };
  }, [sessionId]);
  if (!sessionId) return <Empty>Pick a script in Scripts.</Empty>;
  if (!session) return <Empty>Loading the script…</Empty>;
  if (session.source_format === "rts") {
    return <PhoneScriptEditor key={session.id} session={session} onTest={(text) => onTest(session, text)} testing={testing} />;
  }
  const text = session.source_text ?? "";
  return (
    <div className="flex h-full flex-col">
      <p className="truncate border-b border-slate-800 px-4 py-2 text-mini text-slate-400" title={session.origin_path ?? undefined}>
        {session.origin_path ?? session.name ?? "Script"} · read only on a phone
      </p>
      <div className="min-h-0 flex-1" data-testid="phone-script">
        <pre className="h-full overflow-auto p-3 font-mono text-tiny text-slate-300">{text || "This script is empty."}</pre>
      </div>
    </div>
  );
}

function Results({ sessionId, runId, onRun, period, onPeriod }: {
  sessionId: string | null; runId: string | null; onRun: (id: string) => void;
  period: ResultPeriod; onPeriod: (period: ResultPeriod) => void;
}) {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const [loaded, setLoaded] = useState<RunResult | null>(null);
  const [refresh, setRefresh] = useState(0);

  useEffect(() => {
    const onDone = (e: Event) => {
      if ((e as CustomEvent<{ sessionId?: string }>).detail?.sessionId === sessionId) setRefresh((n) => n + 1);
    };
    window.addEventListener("photondesk:run-completed", onDone);
    return () => window.removeEventListener("photondesk:run-completed", onDone);
  }, [sessionId]);

  useEffect(() => {
    setRuns(null);
    if (!sessionId) return;
    let live = true;
    listRuns(sessionId).then((list) => { if (live) setRuns(list); }).catch(() => { if (live) setRuns([]); });
    return () => { live = false; };
  }, [sessionId, refresh]);

  const completed = (runs ?? []).filter((r) => r.status === "completed").sort((a, b) => b.run_number - a.run_number);
  const pickedId = completed.find((r) => r.id === runId)?.id ?? completed[0]?.id ?? null;

  useEffect(() => {
    if (!sessionId || !pickedId) { setLoaded(null); return; }
    let live = true;
    getRunCached(sessionId, pickedId).then((r) => { if (live) setLoaded(r); }).catch(() => {});
    return () => { live = false; };
  }, [sessionId, pickedId]);

  // Null while the picked run loads: the old one is not drawn, measured or linked.
  const run = loaded && loaded.id === pickedId ? loaded : null;
  // A period outside this run shows the whole run, measured from its starting money.
  const win = useMemo(() => resolveWindow(period, run?.equity_series), [period, run]);
  const { shown, benchmarkMetrics, picker } = useShownRun(run, win);

  const shownId = run?.id ?? null;
  useEffect(() => {
    if (!sessionId || !shownId) return;
    const linked = win && periodToUrl(win.period);
    writeUrlView({ session: sessionId, run: shownId, tab: "overview", baseline: null, period: linked });
    // The wide page (a wider window, a turned tablet) opens on what the phone page showed.
    useResultsViewStore.setState({ pending: { sessionId, runId: shownId, tab: "overview", period: linked } });
  }, [sessionId, shownId, win]);

  if (!sessionId) return <Empty>Pick a script in Scripts or a run in Runs.</Empty>;
  if (runs === null) return <Empty>Loading runs…</Empty>;
  if (completed.length === 0) return <Empty>This script has no finished run yet.</Empty>;
  return (
    <div className="pb-4" data-testid="phone-results">
      <label className="flex items-center gap-2 px-4 py-2 text-tiny text-slate-400">
        Run
        <select
          value={pickedId ?? ""}
          onChange={(e) => onRun(e.target.value)}
          aria-label="Run"
          className="min-h-[40px] flex-1 rounded border border-slate-700 bg-slate-900 px-2 text-slate-200"
        >
          {completed.map((r) => (
            <option key={r.id} value={r.id}>#{r.run_number} · {age(r.created_at)}</option>
          ))}
        </select>
      </label>
      {run && shown ? (
        <>
          {win && run.equity_series && (
            <div className="border-b border-slate-800 px-3 py-1">
              <PeriodBar period={win.period} window={win} dates={run.equity_series.dates} unseenFrom={run.rts?.follow?.unseen}
            simulatedUntil={run.rts?.data_used?.simulated?.until} onChange={onPeriod}>
                {picker && <BenchmarkPicker {...picker} />}
              </PeriodBar>
            </div>
          )}
          <KeyStrip run={run} window={win} benchmarkMetrics={benchmarkMetrics} />
          {run.kind === "rts_test" && <HonestyLine run={run} />}
          <CompareFile key={run.id} run={run} className="mx-3 my-1 min-h-[40px] rounded border border-slate-700 px-3 text-slate-200" />
          <OverviewTab
            run={shown}
            benchmarkMetrics={benchmarkMetrics}
            window={win}
            onRangeChange={(range) => onPeriod(range ? { kind: "custom", start: range[0], end: range[1] } : ALL_PERIOD)}
          />
          {win && <ExposureChart run={run} window={win} />}
          {win && <ReturnSpread equitySeries={shown.equity_series} trades={run.trades} window={win} />}
        </>
      ) : (
        <Empty>Loading the run…</Empty>
      )}
    </div>
  );
}

function Runs({ onPick }: { onPick: (item: RunListItem) => void }) {
  const [items, setItems] = useState<RunListItem[] | null>(null);
  const registry = useMetricRegistry();
  const setConnectOpen = useAgentFollowStore((s) => s.setConnectOpen);
  const load = useCallback(() => {
    listRecentRuns({ limit: 40 }).then((page) => setItems(page.items)).catch(() => setItems([]));
  }, []);
  useEffect(() => {
    load();
    window.addEventListener("photondesk:run-completed", load);
    return () => window.removeEventListener("photondesk:run-completed", load);
  }, [load]);
  return (
    <div>
      <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-1">
        <FollowSwitch />
        <button type="button" onClick={() => setConnectOpen(true)} className="ml-auto min-h-[40px] rounded bg-slate-800 px-3 text-tiny text-slate-200 cursor-pointer">
          Connect agent
        </button>
      </div>
      {items === null ? <Empty>Loading runs…</Empty> : items.length === 0 ? <Empty>No runs yet.</Empty> : (
        <ul aria-label="Recent runs">
          {items.map((r) => (
            <li key={r.id}>
              <button type="button" className={row} onClick={() => onPick(r)} disabled={r.status !== "completed"} data-run-id={r.id}>
                <span className="min-w-0 flex-1">
                  <span className="block truncate text-cozy text-slate-200">
                    {r.session_name ?? "Script"} #{r.run_number}
                    {r.source_kind === "agent" && <span className="ml-2 rounded bg-indigo-900/60 px-1.5 text-mini text-indigo-200">agent</span>}
                  </span>
                  <span className="block truncate font-mono text-mini text-slate-500">
                    {r.status === "completed"
                      ? `${r.cagr == null ? "—" : metricMeta(registry, "CAGR").format(r.cagr)} per year · worst fall ${r.max_dd == null ? "—" : metricMeta(registry, "MaxDD").format(r.max_dd)} · ${(r.trades ?? 0).toLocaleString()} trades`
                      : r.status}
                    {" · "}{age(r.created_at)}
                  </span>
                </span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

function WorkspacePicker({ names, active, onChange }: { names: string[]; active: number; onChange: (index: number) => void }) {
  return (
    <label className="flex items-center gap-2 border-b border-slate-800 px-4 py-2 text-tiny text-slate-400">
      Workspace
      <select
        value={active}
        onChange={(e) => onChange(Number(e.target.value))}
        aria-label="Workspace"
        data-testid="phone-workspace"
        className="min-h-[40px] flex-1 rounded border border-slate-700 bg-slate-900 px-2 text-slate-200"
      >
        {names.map((name, i) => <option key={i} value={i}>{name}</option>)}
      </select>
    </label>
  );
}

export default function PhoneShell({
  sessions, loading, activeSessionId, onSelectSession, workspaceNames, activeWorkspace, onWorkspaceChange, hasLive = false,
}: Props) {
  const [initial] = useState(() => readUrlView());
  const [view, setView] = useState<PhoneView>(
    () => parseLiveLink(window.location.search) ? "live" : initial.session || activeSessionId ? "results" : "files"); // a message links to its book
  const [sessionId, setSessionId] = useState<string | null>(initial.session ?? activeSessionId);
  const [runId, setRunId] = useState<string | null>(initial.run);
  // Kept here, so it stays when the section or the run changes.
  const [period, setPeriod] = useState<ResultPeriod>(() => periodFromUrl(initial.period));

  const pick = useCallback((id: string, run: string | null, next: PhoneView) => {
    setSessionId(id);
    setRunId(run);
    onSelectSession(id);
    setView(next);
  }, [onSelectSession]);

  // What opens a script on a wide screen (links, the agent, run lists) opens it here.
  useEffect(() => {
    const handler = (e: Event) => {
      const d = (e as CustomEvent<{ sessionId?: string; runId?: string; line?: number }>).detail;
      if (d?.sessionId) pick(d.sessionId, d.runId ?? null, d.line ? "script" : "results");
    };
    window.addEventListener("photondesk:open-session", handler);
    return () => window.removeEventListener("photondesk:open-session", handler);
  }, [pick]);

  // Test: save the editor text to the script, start an RTS Test and open Results.
  const [test, setTest] = useState<PhoneTest | null>(null);
  const [testNote, setTestNote] = useState<string | null>(null);
  const progress = useRunProgress(test?.runId ?? null, test?.sessionId ?? "");
  const finishTest = useCallback((done: PhoneTest, error: string | null) => {
    setTest(null);
    setTestNote(error ? `The test failed: ${error}` : null);
    window.dispatchEvent(new CustomEvent("photondesk:run-completed", { detail: done }));
  }, []);
  useEffect(() => {
    if (test && progress.done) finishTest(test, progress.error ?? (progress.cancelled ? "cancelled" : null));
  }, [test, progress.done, progress.error, progress.cancelled, finishTest]);
  const runTest = useCallback(async (session: Session, text: string) => {
    if (test) return;
    setTestNote(null);
    try {
      await updateSessionSource(session.id, { source_text: text, source_format: "rts" });
      const run = await startRun(session.id, "rts_test", { engine_options: session.engine_options ?? undefined });
      setRunId(run.id);
      setView("results");
      if (run.reused || TERMINAL_RUN_STATUSES.has(run.status)) {
        finishTest({ sessionId: session.id, runId: run.id }, run.status === "failed" ? run.error_message ?? "Run failed" : null);
        if (run.reused) setTestNote(`Nothing changed since run #${run.run_number}: showing it.`);
      } else {
        setTest({ sessionId: session.id, runId: run.id });
      }
    } catch (error) {
      setTestNote(`Could not start the test: ${error instanceof Error ? error.message : String(error)}`);
    }
  }, [finishTest, test]);

  return (
    <div className="flex h-full flex-col" data-testid="phone-shell">
      {(test || testNote) && (
        <p role="status" data-testid="phone-test-status" className="border-b border-slate-800 bg-slate-900 px-4 py-1.5 text-mini text-slate-300">
          {test ? `Testing… ${Math.round(progress.percent)}%` : testNote}
        </p>
      )}
      <main className="min-h-0 flex-1 overflow-y-auto" aria-label={TABS.find((t) => t.id === view)?.label}>
        {view === "files" && workspaceNames && activeWorkspace !== undefined && onWorkspaceChange && (
          <WorkspacePicker names={workspaceNames} active={activeWorkspace} onChange={onWorkspaceChange} />
        )}
        {view === "files" && <Files sessions={sessions} loading={loading} activeSessionId={sessionId} onPick={(id) => pick(id, null, "results")} />}
        {view === "script" && <Script sessionId={sessionId} onTest={(session, text) => { void runTest(session, text); }} testing={!!test} />}
        {view === "results" && <Results key={sessionId} sessionId={sessionId} runId={runId} onRun={setRunId} period={period} onPeriod={setPeriod} />}
        {view === "live" && (hasLive ? <Suspense fallback={<Empty>Loading…</Empty>}><LiveDashboard phone /></Suspense> : <Empty>Connecting to PhotonLive…</Empty>)}
        {view === "runs" && <Runs onPick={(r) => pick(r.session_id, r.id, "results")} />}
      </main>
      <nav aria-label="Phone sections" className="grid auto-cols-fr grid-flow-col border-t border-slate-700 bg-slate-900 pb-[env(safe-area-inset-bottom)]">
        {TABS.filter((t) => t.id !== "live" || hasLive).map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => setView(t.id)}
            aria-current={view === t.id ? "page" : undefined}
            data-testid={`phone-tab-${t.id}`}
            className={`flex min-h-[56px] flex-col items-center justify-center gap-0.5 text-mini cursor-pointer ${view === t.id ? "text-indigo-300" : "text-slate-400"}`}
          >
            {t.icon}
            {t.label}
          </button>
        ))}
      </nav>
    </div>
  );
}
