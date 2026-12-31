// What a person can do with one script: the buttons its server allows, and the windows behind them. What is sold and
// when is the server's sentence, asked for before the yes.

import { useState } from "react";
import { scriptAction } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { useLiveStore } from "@/stores/liveStore";
import type { ActionAnswer, LiveScript } from "@/types/live";
import { DANGER, FIELD, PLAIN, PRIMARY, RealMoney, errorText, parseMoney, usd } from "./liveFormat";

interface Props {
  script: LiveScript;
  /** The PhotonLive it runs on. */
  daemon: string;
  /** Money of its account that no script has. */
  free: number | null;
  /** The server does not answer now. */
  off?: boolean;
  /** "Pause all" holds: nothing can be resumed alone. */
  allPaused?: boolean;
  phone?: boolean;
  onOrders?: () => void;
}

/** What can be taken out now: the part that is not in shares. */
const cash = (s: LiveScript): number =>
  Math.max(0, Math.floor((s.value ?? 0) - s.holds.reduce((sum, row) => sum + Math.abs(row.value ?? Infinity), 0)));

export default function ScriptActions({ script, daemon, free, off, allPaused, phone, onOrders }: Props) {
  const fetchOverview = useLiveStore((s) => s.fetchOverview);
  const [asked, setAsked] = useState<{ action: "pause" | "stop"; answer: ActionAnswer | null } | null>(null);
  const [money, setMoney] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [said, setSaid] = useState<string | null>(null);

  /** One call at a time; a refusal shows where the person is, in the window or under the buttons. */
  const call = async (action: "pause" | "resume" | "stop" | "money", body: { confirm?: boolean; money?: number }) => {
    setBusy(action);
    setError(null);
    try {
      return await scriptAction(script.id, action, body, daemon);
    } catch (e) {
      setError(errorText(e));
      return null;
    } finally {
      setBusy(null);
    }
  };
  const done = (answer: ActionAnswer | null) => {
    if (!answer) return;
    setAsked(null);
    setMoney(null);
    setSaid(answer.sells?.length ? answer.say : null);
    void fetchOverview();
  };
  const pause = async () => {
    const answer = await call("pause", { confirm: false });
    if (answer?.sells?.length) setAsked({ action: "pause", answer });
    else if (answer) done(await call("pause", { confirm: true }));
  };
  const stop = async () => {
    setAsked({ action: "stop", answer: null });
    const answer = await call("stop", { confirm: false });
    setAsked((open) => open && answer ? { action: "stop", answer } : open); // closed meanwhile stays closed
  };
  const close = () => { if (!busy || !asked?.answer) { setAsked(null); setMoney(null); setError(null); } };

  const can = (action: LiveScript["can"][number]) => script.can.includes(action);
  const amount = parseMoney(money ?? "");
  const [least, most] = [Math.max(0, (script.money ?? 0) - cash(script)), (script.money ?? 0) + Math.max(0, Math.floor(free ?? 0))];
  const wait = off || busy !== null;
  const windowOpen = asked !== null || money !== null;
  const real = script.kind === "real";
  const badge = real && <p className="mb-3"><RealMoney /></p>;
  const refusal = error && <p role="alert" className="mb-3 whitespace-pre-line text-snug text-red-300">{error}</p>;
  return (
    <>
      <div className="flex flex-wrap gap-2">
        {!phone && can("resume") && <button type="button" disabled={wait || allPaused} className={PRIMARY} onClick={async () => done(await call("resume", {}))}>{busy === "resume" ? "Starting…" : "Resume"}</button>}
        {can("pause") && <button type="button" disabled={wait} className={PLAIN} onClick={() => void pause()}>{busy === "pause" ? "Pausing…" : "Pause"}</button>}
        {can("stop") && <button type="button" disabled={wait} className={DANGER} onClick={() => void stop()}>Stop and sell</button>}
        {!phone && can("money") && <button type="button" disabled={wait} className={PLAIN} onClick={() => setMoney(String(script.money ?? ""))}>Money</button>}
        {!phone && onOrders && can("orders") && <button type="button" className={PLAIN} onClick={onOrders}>Next orders</button>}
      </div>
      {!windowOpen && error && <p role="alert" className="mt-2 whitespace-pre-line text-snug text-red-300">{error}</p>}
      {said && <p role="status" className="mt-2 text-snug text-slate-300">{said}</p>}
      <ConfirmDialog
        open={asked !== null}
        large
        red={real}
        working={busy !== null}
        title={asked?.action === "pause" ? `Pause ${script.name}?` : `Stop ${script.name} and sell?`}
        message={asked?.answer?.say ?? (error ? "" : "Reading what it holds…")}
        confirmLabel={busy && asked?.answer ? "Working…" : asked?.action === "pause" ? "Pause" : "Stop and sell"}
        danger
        confirmDisabled={busy !== null || !asked?.answer}
        onConfirm={async () => { if (asked) done(await call(asked.action, { confirm: true })); }}
        onCancel={close}
      >{badge}{refusal}</ConfirmDialog>
      <ConfirmDialog
        open={money !== null}
        large
        red={real}
        working={busy !== null}
        title={`Money of ${script.name}`}
        message={`You gave it ${usd(script.money)}.`}
        confirmLabel={busy ? "Working…" : "Change"}
        confirmDisabled={busy !== null || amount === null || amount === script.money}
        onConfirm={async () => { if (amount !== null) done(await call("money", { money: amount })); }}
        onCancel={close}
      >
        {badge}
        <label className="mb-2 flex flex-wrap items-center gap-3 text-reg text-slate-200">New amount
          <span>$ <input autoFocus value={money ?? ""} onChange={(e) => setMoney(e.target.value)} inputMode="decimal" className={`${FIELD} w-36 tabular-nums`} /></span>
        </label>
        <p className="mb-4 text-snug text-slate-400">
          From {usd(least)} to {usd(most)} now. {least > 0 && "The rest is in shares: this never sells any. "}The new size counts from the next buy.
        </p>
        {refusal}
      </ConfirmDialog>
    </>
  );
}
