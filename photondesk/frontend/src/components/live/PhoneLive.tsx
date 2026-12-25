// Live on a phone: the books, and of one book what is wrong now and its last day. It reads; the one action is Halt,
// with the same confirmation as on a wide screen. Starting, stopping and changing a book stay on the wide page.

import { useEffect, useState } from "react";
import TabBar, { tabPanelId } from "@/components/common/TabBar";
import { useLiveNow } from "@/hooks/useLiveNow";
import { useLiveStore } from "@/stores/liveStore";
import type { OverviewDeployment } from "@/types/live";
import OperatorActionDialog from "./OperatorActionDialog";
import { NowLine, ProblemsLabel, ProblemsNow } from "./ProblemsNow";
import NextOrdersPanel from "./NextOrdersPanel";
import TodayPanel from "./TodayPanel";
import { LevelBadge } from "./liveFormat";

const POLL_MS = 30_000;
const TABS = ["Today", "Problems"] as const;
type Tab = (typeof TABS)[number];
type Book = OverviewDeployment & { daemon: string };

function BookPage({ id, book, onBack }: { id: string; book: Book | undefined; onBack?: () => void }) {
  const now = useLiveNow(id, POLL_MS);
  const requestedTab = useLiveStore((s) => s.requestedTab);
  const linkedDay = useLiveStore((s) => s.accountStateDate);
  const haltDeployment = useLiveStore((s) => s.haltDeployment);
  const [tab, setTab] = useState<Tab>(requestedTab === "Problems" ? "Problems" : "Today");
  const [halting, setHalting] = useState(false);
  const state = now.liveState?.state;
  return (
    <div className="space-y-3 p-3" data-testid="phone-book">
      {onBack && <button type="button" onClick={onBack} className="min-h-[40px] text-tiny text-indigo-300 cursor-pointer">‹ All books</button>}
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="min-w-0 break-words text-cozy font-semibold text-slate-200">{book?.name ?? id}</h2>
        {state && <span className="text-tiny text-slate-300">{now.error && "last known: "}{state}</span>}
        {!now.error && now.liveState?.level && <LevelBadge level={now.liveState.level} />}
        {book?.mode === "live" && <span className="rounded bg-red-600 px-1.5 py-0.5 text-mini font-semibold text-white">REAL MONEY</span>}
        {state === "active" && (
          <button type="button" onClick={() => setHalting(true)}
            className="ml-auto min-h-[40px] rounded border border-red-500/40 px-4 text-tiny font-semibold text-red-300 cursor-pointer">Halt</button>
        )}
      </div>
      <TabBar tabs={TABS} value={tab} onChange={setTab} ariaLabel="Book views" idPrefix="phone-live"
        label={(name) => <span className="inline-flex min-h-[36px] items-center">{name === "Problems" ? <ProblemsLabel problems={now.problems} /> : name}</span>}
        className="border-b border-slate-800" />
      <div id={tabPanelId("phone-live")} role="tabpanel" className="space-y-3">
        {tab === "Today" ? (
          <>
            <NowLine now={now} onOpen={() => setTab("Problems")} />
            <NextOrdersPanel deploymentId={id} />
            <TodayPanel brief deploymentId={id} active={state !== "disabled"} liveState={now.liveState} linkedDay={linkedDay} />
          </>
        ) : <ProblemsNow now={now} />}
      </div>
      <OperatorActionDialog action={halting ? "halt" : null} target={`${book?.name ?? id} · ${book?.broker_ref ?? ""}`} live={book?.mode === "live"}
        onConfirm={async (_, reason) => { await haltDeployment(id, reason || undefined); now.refresh(); }}
        onClose={() => setHalting(false)} />
    </div>
  );
}

export default function PhoneLive() {
  const { overview, overviewError, linkError, selectedDeploymentId: selected, fetchDaemons, fetchOverview, openDeployment, selectDeployment } = useLiveStore();
  useEffect(() => {
    void fetchDaemons();
    void fetchOverview();
    const timer = setInterval(fetchOverview, POLL_MS);
    return () => clearInterval(timer);
  }, [fetchDaemons, fetchOverview]);

  const books: Book[] = (overview?.daemons ?? []).flatMap((d) => d.deployments.map((row) => ({ ...row, daemon: d.name })));
  const down = (overview?.daemons ?? []).filter((d) => !d.available);
  return (
    <div>
      {linkError && <p role="alert" className="px-3 pt-3 text-tiny text-red-300">Could not open the link: {linkError}</p>}
      {(down.length > 0 || overviewError) && (
        <p role="alert" className="px-3 pt-3 text-tiny text-amber-300">
          No answer from PhotonLive{down.length > 0 && books.length > 0 ? ` (${down.map((d) => d.name).join(", ")})` : ""}. A book that runs goes on.
        </p>
      )}
      {selected ? (
        <BookPage key={selected} id={selected} book={books.find((b) => b.deployment_id === selected)} onBack={() => selectDeployment(null)} />
      ) : !overview ? (
        !overviewError && <p className="px-4 py-8 text-center text-tiny text-slate-400">Loading the books…</p>
      ) : books.length === 0 ? (
        down.length === 0 && <p className="px-4 py-8 text-center text-tiny text-slate-400">No book yet.</p>
      ) : (
        <ul aria-label="Books">
          {[...books].sort((a, b) => Number(a.state === "disabled") - Number(b.state === "disabled")).map((b) => (
            <li key={`${b.daemon}:${b.deployment_id}`}>
              <button type="button" onClick={() => openDeployment(b.daemon, b.deployment_id)}
                className="flex min-h-[48px] w-full items-center gap-2 border-b border-slate-800 px-4 py-2 text-left active:bg-slate-800 cursor-pointer">
                <span className="min-w-0 flex-1 truncate text-cozy text-slate-200">{b.name}</span>
                {b.state !== "disabled" && b.level && <LevelBadge level={b.level} />}
                <span className="text-tiny text-slate-400">{b.state}</span>
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
