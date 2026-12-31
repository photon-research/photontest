// One line of the Live page: how a script is, what comes next, and what can be done with it.

import type { LiveScript, OverviewDeployment } from "@/types/live";
import BuyMissing from "./BuyMissing";
import ScriptActions from "./ScriptActions";
import { RealMoney, fmtPnl, pnlClass, usd, usdChange } from "./liveFormat";

const DOTS: Record<LiveScript["state"], string> = {
  running: "bg-green-400", paused: "bg-slate-500", stopping: "bg-amber-400", stopped: "bg-slate-600", needs_you: "bg-amber-400",
};
const STATE: Record<LiveScript["state"], string> = {
  running: "Running", paused: "Paused", stopping: "Stopping", stopped: "Stopped", needs_you: "Needs you",
};

function Change({ value, currency }: { value: number | null | undefined; currency?: string }) {
  if (value === null || value === undefined || Math.round(value) === 0) return null;
  return <span className={pnlClass(value)}>{currency && currency !== "USD" ? fmtPnl(value, currency) : usdChange(Math.round(value))} today</span>;
}

/** The first line of a card; the name opens the page of its script. */
function Head({ name, dot, state, real, onOpen, children }: {
  name: string; dot: string; state: string; real: boolean; onOpen?: () => void; children?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
      <span role="img" aria-label={state} title={state} className={`h-2.5 w-2.5 flex-shrink-0 rounded-full ${dot}`} />
      <h3 className="min-w-0 break-words text-base font-semibold text-slate-100">
        {onOpen ? <button type="button" onClick={onOpen} className="text-left hover:underline cursor-pointer">{name}</button> : name}
      </h3>
      {real && <RealMoney />}
      <span className="ml-auto flex flex-wrap items-baseline gap-x-2 text-reg tabular-nums text-slate-100">{children}</span>
    </div>
  );
}

const CARD = "rounded-xl border bg-slate-900/50 px-4 py-3.5";

export function ScriptCard({ script, daemon, free, off, lost, allPaused, phone, onOpen, onOrders }: {
  /** PhotonLive does not answer: this is what it said last, and nothing comes next. */
  lost?: boolean;
  script: LiveScript; daemon: string; free: number | null; off?: boolean; allPaused?: boolean; phone?: boolean; onOpen?: () => void; onOrders?: () => void;
}) {
  return (
    <article aria-label={script.name} className={`${CARD} space-y-1.5 ${script.state === "needs_you" ? "border-amber-400/70" : "border-slate-700"}`}>
      <Head name={script.name} dot={lost ? "bg-slate-600" : DOTS[script.state]} state={lost ? "Not known now" : STATE[script.state]} real={script.kind === "real"} onOpen={onOpen}>
        {script.state !== "stopped" && <>{script.value !== null && usd(script.value)} <Change value={script.day_change} /></>}
      </Head>
      <p className="text-reg text-slate-200">{lost && "Last known: "}{script.headline}</p>
      {script.detail && <p className="text-snug text-slate-400">{script.detail}</p>}
      {script.todo && <p className="text-reg text-amber-200">{script.todo}</p>}
      {!lost && script.next_say && <p className="text-snug text-slate-400">Decides next: {script.next_say.replace(/^Next: /, "")}</p>}
      {!off && !phone && !allPaused && (!onOpen || script.state === "needs_you") && ["running", "needs_you"].includes(script.state) && script.can.includes("trade")
        && <BuyMissing script={script} daemon={daemon} />}
      <div className="pt-1.5 empty:hidden"><ScriptActions script={script} daemon={daemon} free={free} off={off} allPaused={allPaused} phone={phone} onOrders={onOrders} /></div>
    </article>
  );
}

const when = (iso: string) => new Date(iso).toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** What runs from a config file: it has no sentences of its own, and its actions are on its page. */
export function BookCard({ book, onOpen }: { book: OverviewDeployment; onOpen: () => void }) {
  const look = book.state === "halted" || (book.state === "active" && !!book.level && !["ok", "info"].includes(book.level));
  const day = book.pnl.day?.value;
  return (
    <article aria-label={book.name} className={`${CARD} space-y-1 ${look ? "border-amber-400/70" : "border-slate-700"}`}>
      <Head name={book.name} dot={look ? "bg-amber-400" : book.state === "active" ? "bg-green-400" : "bg-slate-600"} real={book.mode === "live"} onOpen={onOpen}
        state={look ? "Needs a look" : book.state === "active" ? "Running" : "Off"}><Change value={day} currency={book.pnl.currency} /></Head>
      <p className="text-reg text-slate-200">
        {book.state === "halted" ? "It stopped itself. Open it to see why." : book.state !== "active" ? "Off." : look ? "Running, with something to look at. Open it to see what." : "Running."}
      </p>
      {book.state === "active" && book.next_cycle_due_at && <p className="text-snug text-slate-400">Next: {when(book.next_cycle_due_at)}, your time.</p>}
    </article>
  );
}
