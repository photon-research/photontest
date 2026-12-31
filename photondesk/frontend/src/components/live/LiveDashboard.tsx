// The Live page, on a wide screen and on a phone: every script that trades, as one list of cards. A card opens its page.

import { useCallback, useEffect, useState } from "react";
import { getSetup } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { lostSince, useLiveStore } from "@/stores/liveStore";
import type { LiveAccount, OverviewDaemon, SetupState } from "@/types/live";
import ConnectBroker, { SetupMore, StartHere, StartPhotonLive } from "./ConnectBroker";
import DeploymentDetail from "./DeploymentDetail";
import { BookCard, ScriptCard } from "./ScriptCard";
import ScriptPage from "./ScriptPage";
import { PLAIN, errorText, usd } from "./liveFormat";

const POLL_MS = 30_000;
const clock = (at: number) => new Date(at).toTimeString().slice(0, 5);
const label = (a: LiveAccount) => a.kind === "real" ? `Real account at ${a.broker}` : `Paper account at ${a.broker}`;
const freeOf = (daemon: OverviewDaemon, ref: string) => daemon.accounts.find((a) => a.ref === ref)?.free ?? null;

function PauseAll({ daemon }: { daemon: OverviewDaemon }) {
  const pauseAll = useLiveStore((s) => s.pauseAll);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const paused = daemon.kill_switch_active === true;
  const change = async () => {
    setBusy(true);
    setError(null);
    try {
      await pauseAll(daemon.name, !paused);
      setOpen(false);
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  if (!paused && ![...daemon.scripts, ...daemon.deployments].some((row) => ["running", "needs_you", "stopping", "active"].includes(row.state))) return null;
  return (
    <>
      <button type="button" className={PLAIN} disabled={busy} onClick={() => { setError(null); setOpen(true); }}>{paused ? "Allow orders again" : "Pause all"}</button>
      <ConfirmDialog open={open} large danger={!paused} confirmDisabled={busy} confirmLabel={busy ? "Working…" : paused ? "Allow orders again" : "Pause all"}
        title={paused ? "Allow orders again?" : "Pause everything?"}
        message={paused ? "Each script stays paused until you press Resume on it."
          : "Nothing new is decided, and planned sales wait too. Everything keeps its shares, and stops at the broker stay. To get out of the shares, stop each script instead."}
        onConfirm={() => void change()} onCancel={() => { if (!busy) setOpen(false); }}>
        {error && <p role="alert" className="mb-3 whitespace-pre-line text-snug text-red-300">{error}</p>}
      </ConfirmDialog>
    </>
  );
}

/** One PhotonLive: its accounts, then its cards. */
function Group({ daemon, named, phone, setup, onSetup, open }: {
  daemon: OverviewDaemon; named: boolean; phone?: boolean; open: (id: string) => void;
  /** Where it is: only the one of this computer can be started and set up here. */
  setup: SetupState | null; onSetup: (said: string) => void;
}) {
  const here = setup?.here === true;
  const off = !daemon.available;
  // A book of a config file that is off and holds nothing is as good as stopped.
  const over = (s: (typeof daemon.scripts)[number]) => s.state === "stopped" || (!!s.book && s.state === "paused" && s.holds.length === 0);
  const scripts = daemon.scripts.filter((s) => !over(s));
  const books = daemon.deployments.filter((b) => b.state !== "disabled");
  const stopped = daemon.scripts.filter(over);
  const idle = daemon.deployments.filter((b) => b.state === "disabled");
  const card = (s: (typeof scripts)[number]) => (
    <li key={s.id}><ScriptCard script={s} daemon={daemon.name} free={freeOf(daemon, s.account)} off={off} lost={off && !daemon.busy} allPaused={!!daemon.kill_switch_active} phone={phone} onOpen={() => open(s.id)} onOrders={() => open(s.id)} /></li>
  );
  const bookCard = (b: (typeof books)[number]) => <li key={b.deployment_id}><BookCard book={b} onOpen={() => open(b.deployment_id)} /></li>;
  return (
    <section aria-label={named ? daemon.name : "Scripts"} className="space-y-3">
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="min-w-0 flex-1 text-snug text-slate-400">
          {named && <h2 className="text-reg font-semibold text-slate-200">{daemon.name}</h2>}
          {daemon.accounts.map((a) => (
            <p key={a.ref}><span className="text-slate-200">{label(a)}{a.value !== null && `, ${usd(a.value)}`}.</span>{a.free !== null && ` Free: ${usd(a.free)}.`}
              {a.free === null && a.say && <span className="text-amber-200"> {a.say}</span>}</p>
          ))}
        </div>
        {!off && <PauseAll daemon={daemon} />}
      </div>
      {here && !off && setup.accounts.length > 0 && <SetupMore setup={setup} onDone={onSetup} />}
      {off && (
        <div role="status" className="space-y-2 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-snug text-amber-100">
          <p>{daemon.busy ? "PhotonLive is busy, for example starting a script. You see what it said last."
            : daemon.faulty ? "PhotonLive runs, and it could not say how your scripts are. Look at its log or ask for help."
            : <>No answer from PhotonLive{daemon.answeredAt ? ` since ${clock(daemon.answeredAt)}` : ""}. {here
              ? "It does not run on this computer now, so no script decides anything. Shares and stops stay at the broker."
              : "A script that runs goes on. You cannot stop it from here: use the computer it runs on."}</>}</p>
          {here && !daemon.busy && !daemon.faulty && <StartPhotonLive onDone={onSetup} />}
        </div>
      )}
      {daemon.kill_switch_active && <p role="status" className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-snug text-amber-100">Everything is paused. Nothing sends new orders. To go on: Allow orders again, then Resume on each script.</p>}
      {scripts.length + books.length > 0 && <ul className="space-y-3">{scripts.map(card)}{books.map(bookCard)}</ul>}
      {!off && scripts.length + books.length === 0 && <p className="py-6 text-center text-reg text-slate-300">No script trades now. Open a script, press Test, then Trade.</p>}
      {stopped.length + idle.length > 0 && (
        <details>
          <summary className="min-h-9 cursor-pointer py-2 text-snug text-slate-400">Stopped ({stopped.length + idle.length})</summary>
          <ul className="space-y-3">{stopped.map(card)}{idle.map(bookCard)}</ul>
        </details>
      )}
    </section>
  );
}

const NOTICE = "flex items-start gap-3 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-snug text-red-200";

export default function LiveDashboard({ phone = false }: { phone?: boolean }) {
  const { overview, overviewError, selectedDaemon, selectedDeploymentId: selected, linkError, notice,
    fetchOverview, openDeployment, selectDeployment, setLinkError, setNotice } = useLiveStore();
  const lost = useLiveStore(lostSince);
  const [setup, setSetup] = useState<SetupState | null>(null);
  const [said, setSaid] = useState(""); // by the set-up: what it saved, and whether PhotonLive runs by itself

  useEffect(() => {
    void fetchOverview();
    const timer = setInterval(() => void fetchOverview(), POLL_MS);
    return () => clearInterval(timer);
  }, [fetchOverview]);

  const daemons = overview?.daemons ?? [];
  const only = daemons.length === 1 ? daemons[0] : null;
  const empty = !!only && only.scripts.length + only.deployments.length + only.accounts.length === 0;
  // It never answered since this page is open, or it answers and has no broker yet.
  const first = empty && !only.busy && !only.faulty && !only.answeredAt ? "silent" : empty && only.available ? "no broker" : null;
  const look = useCallback((words: string) => {
    setSaid(words);
    void fetchOverview();
    getSetup().then(setSetup, () => setSetup(null));
  }, [fetchOverview]);
  const silent = daemons.some((d) => !d.available && !d.busy && !d.faulty);
  useEffect(() => { getSetup().then(setSetup, () => setSetup(null)); }, [first, silent]);

  const daemon = daemons.find((d) => d.name === selectedDaemon) ?? daemons[0];
  const script = selected ? daemon?.scripts.find((s) => s.id === selected) : undefined;
  const notices = (
    <>
      {notice && <div role="alert" className={NOTICE}><span className="flex-1 break-words">{notice}</span>
        <button type="button" onClick={() => setNotice(null)} className="cursor-pointer underline">Dismiss</button></div>}
      {linkError && <div role="alert" className={NOTICE}><span className="flex-1">Could not open the link: {linkError}</span>
        <button type="button" onClick={() => setLinkError(null)} className="cursor-pointer underline">Dismiss</button></div>}
      {overviewError && <div role="alert" className={NOTICE}>The list could not be read: {overviewError}</div>}
    </>
  );
  const setupSaid = said && (
    <div role="status" className="mx-auto mt-4 flex max-w-xl items-start gap-3 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-snug text-slate-200">
      <span className="min-w-0 flex-1 whitespace-pre-line break-words">{said}</span>
      <button type="button" onClick={() => setSaid("")} className="cursor-pointer underline">Dismiss</button>
    </div>
  );
  const page = "mx-auto w-full space-y-4 p-4";
  let body: React.ReactNode;
  if (selected) {
    body = (
      <div className={`${page} max-w-5xl`}>
        <button type="button" onClick={() => selectDeployment(null)} className="min-h-9 text-snug text-indigo-300 hover:text-indigo-200 cursor-pointer">‹ All scripts</button>
        {notices}
        {lost !== null && <p role="status" className="text-snug text-amber-200">No answer from PhotonLive since {clock(lost)}. You see what it said last.</p>}
        {script && !script.book && daemon ? <ScriptPage key={selected} script={script} daemon={daemon.name} free={freeOf(daemon, script.account)} off={!daemon.available} lost={lost !== null} allPaused={!!daemon.kill_switch_active} phone={phone} />
          : overview && <DeploymentDetail key={selected} deploymentId={selected} phone={phone} />}
      </div>
    );
  } else if (first && setup) {
    body = <>{notices}{setupSaid}{first === "silent" && (!setup.here || setup.accounts.length > 0)
      ? <StartHere setup={setup} onDone={look} /> : <ConnectBroker setup={setup} onDone={look} />}</>;
  } else {
    body = (
      <div className={`${page} max-w-3xl`}>
        {!phone && <h1 className="text-lg font-semibold text-slate-100">Live</h1>}
        {notices}
        {setupSaid}
        {(!overview && !overviewError) || first ? <p role="status" className="py-6 text-center text-reg text-slate-400">Connecting to PhotonLive…</p>
          : daemons.map((d) => <Group key={d.name} daemon={d} named={daemons.length > 1} phone={phone} setup={setup} onSetup={look} open={(id) => openDeployment(d.name, id)} />)}
      </div>
    );
  }
  return <div data-live-page className="h-full overflow-y-auto bg-slate-950">{body}</div>;
}
