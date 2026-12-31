// One script: its card, then its day, its account and its trades. What only an expert reads is in the fold at the end.

import { useState } from "react";
import TabBar, { tabPanelId } from "@/components/common/TabBar";
import { useLiveNow } from "@/hooks/useLiveNow";
import { useLiveStore } from "@/stores/liveStore";
import type { LiveScript } from "@/types/live";
import AccountStatePanel from "./AccountStatePanel";
import AlertsPanel from "./AlertsPanel";
import AuditLogPanel from "./AuditLogPanel";
import EquityChart from "./EquityChart";
import FaultTablePanel from "./FaultTablePanel";
import LiveStatusPanel from "./LiveStatusPanel";
import NextOrdersPanel from "./NextOrdersPanel";
import PositionTable from "./PositionTable";
import { ProblemsNow } from "./ProblemsNow";
import { ScriptCard } from "./ScriptCard";
import TodayPanel from "./TodayPanel";
import TradesDownload from "./TradesDownload";
import { fmtNum, usd } from "./liveFormat";

const POLL_MS = 30_000;
const TABS = ["Today", "Account", "Trades"] as const;
type Tab = (typeof TABS)[number];

function Holdings({ script }: { script: LiveScript }) {
  return (
    <>
      <dl className="flex flex-wrap gap-x-8 gap-y-2 text-reg">
        {([["Money you gave it", script.money], ["Worth now", script.value]] as const).map(([label, value]) => (
          <div key={label}><dt className="text-snug text-slate-400">{label}</dt><dd className="tabular-nums text-slate-100">{usd(value)}</dd></div>
        ))}
      </dl>
      {script.holds.length === 0 ? <p className="text-reg text-slate-300">It holds no shares now.</p> : (
        <table aria-label="Holds" className="w-full max-w-md text-reg text-slate-200">
          <thead><tr className="text-left text-snug text-slate-400"><th className="font-normal">Holds</th><th className="text-right font-normal">Shares</th><th className="text-right font-normal">Worth</th></tr></thead>
          <tbody className="tabular-nums">
            {script.holds.map((row) => (
              <tr key={row.symbol} className="border-t border-slate-800"><td className="py-1.5">{row.symbol}</td><td className="text-right">{fmtNum(row.shares)}</td><td className="text-right">{usd(row.value)}</td></tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}

function Expert({ id }: { id: string }) {
  const now = useLiveNow(id, POLL_MS);
  const [day, setDay] = useState<string | null>(null);
  return (
    <div className="mt-3 space-y-4">
      <ProblemsNow now={now} />
      {now.liveState && <LiveStatusPanel state={now.liveState} />}
      <AccountStatePanel deploymentId={id} date={day} onDateChange={setDay} pollIntervalMs={POLL_MS} />
      <AlertsPanel deploymentId={id} />
      <FaultTablePanel deploymentId={id} activeFaults={now.liveState?.faults ?? []} />
      <AuditLogPanel deploymentId={id} refreshKey={0} />
    </div>
  );
}

export default function ScriptPage({ script, daemon, free, off, lost, allPaused, phone }: {
  script: LiveScript; daemon: string; free: number | null; off?: boolean; lost?: boolean; allPaused?: boolean; phone?: boolean;
}) {
  const requestedTab = useLiveStore((s) => s.requestedTab);
  const linkedDay = useLiveStore((s) => s.accountStateDate);
  const [tab, setTab] = useState<Tab>(requestedTab === "Positions" ? "Account" : "Today");
  const [expert, setExpert] = useState(false);
  return (
    <div className="space-y-4">
      <ScriptCard script={script} daemon={daemon} free={free} off={off} lost={lost} allPaused={allPaused} phone={phone} />
      <TabBar tabs={TABS} value={tab} onChange={setTab} ariaLabel="Script views" idPrefix="live-script" className="border-b border-slate-800"
        label={(name) => <span className="inline-flex min-h-6 items-center text-snug">{name}</span>} />
      <div id={tabPanelId("live-script")} role="tabpanel" className="space-y-4">
        {tab === "Today" && (
          <>
            {!["stopped", "stopping"].includes(script.state) && <NextOrdersPanel deploymentId={script.id} />}
            <TodayPanel brief={phone} deploymentId={script.id} active={script.state !== "paused" && script.state !== "stopped"} liveState={null} linkedDay={linkedDay} />
          </>
        )}
        {tab === "Account" && (
          <>
            {script.state === "stopped" ? <p className="text-reg text-slate-300">It holds no shares, and its money is free.</p> : <Holdings script={script} />}
            <EquityChart deploymentId={script.id} says="What this script is worth. Money you gave it or took out is part of it." />
          </>
        )}
        {tab === "Trades" && (
          <>
            <PositionTable deploymentId={script.id} empty={script.holds.length ? "Its fills are not here yet. Look again after its next run." : "No trades yet."} />
            <TradesDownload deploymentId={script.id} name={script.name} />
          </>
        )}
      </div>
      {!phone && (
        <details onToggle={(e) => { if (e.target === e.currentTarget) setExpert(e.currentTarget.open); }} className="border-t border-slate-800 pt-3">
          <summary className="cursor-pointer text-snug text-slate-400">Expert</summary>
          {expert && <Expert id={script.id} />}
        </details>
      )}
    </div>
  );
}
