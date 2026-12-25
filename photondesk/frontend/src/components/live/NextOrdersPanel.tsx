// What the book does at its next event: the day and time, and on a click its orders. Nothing is worked out by itself:
// that reads the account and the prices and steps the book once on the server.

import { useCallback, useEffect, useState } from "react";
import * as api from "@/api/live";
import type { NextOrders } from "@/types/live";
import { errorText, fmtTime } from "./liveFormat";

const POLL_MS = 30_000;
const SLOW_MS = 5_000;

function age(from: string): string {
  const minutes = Math.max(0, Math.round((Date.now() - new Date(from).getTime()) / 60_000));
  return minutes < 1 ? "just now" : minutes < 60 ? `${minutes} min ago` : `${Math.floor(minutes / 60)} h ago`;
}

export default function NextOrdersPanel({ deploymentId }: { deploymentId: string }) {
  const [next, setNext] = useState<NextOrders | null>(null);
  const [asking, setAsking] = useState(false);
  const [slow, setSlow] = useState(false);
  const [symbol, setSymbol] = useState("");
  const [problem, setProblem] = useState<string | null>(null);

  const look = useCallback(() => api.getNextOrders(deploymentId).then(setNext, () => setNext(null)), [deploymentId]);
  useEffect(() => {
    void look();
    const timer = setInterval(look, POLL_MS); // stored state only; an answer goes once an event or a fill came
    return () => clearInterval(timer);
  }, [look]);

  const ask = (about = "") => {
    setAsking(true);
    setProblem(null);
    const timer = setTimeout(() => setSlow(true), SLOW_MS);
    api.getNextOrders(deploymentId, true, about)
      .then(setNext, (e: unknown) => setProblem(errorText(e)))
      .finally(() => { clearTimeout(timer); setSlow(false); setAsking(false); });
  };

  if (!next) return null; // no answer now, or a server without it: the lines around this one say so
  const { answer } = next;
  return (
    <section aria-label="Next orders" className="space-y-1.5 rounded border border-slate-800 bg-slate-900/40 p-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-tiny text-slate-200">
        <span>{next.when && <><span className="font-semibold">Next:</span> {next.when}. </>}{next.say}</span>
        {next.can_ask && (
          <button type="button" onClick={() => ask()} disabled={asking}
            className="min-h-[32px] rounded border border-slate-600 px-3 text-tiny text-slate-100 hover:bg-slate-800 disabled:opacity-60 cursor-pointer">
            {asking ? "Reading the account and the prices…" : answer ? "Ask again" : "Show the next orders"}
          </button>
        )}
      </div>
      {slow && <p role="status" className="text-tiny text-slate-400">Still reading the prices. The first time takes up to a quarter of a minute.</p>}
      {problem && <p role="alert" className="text-tiny text-amber-300">No orders to show: {problem}</p>}
      {answer && !problem && (
        <>
          {answer.say && <p className="text-tiny text-slate-200">{answer.say}</p>}
          {answer.orders.length > 0 && (
            <ul aria-label="Orders" className="max-h-72 overflow-y-auto text-tiny text-slate-200">
              {answer.orders.map((row, i) => (
                <li key={i} className="flex flex-wrap justify-between gap-x-3 border-b border-slate-800/60 py-1">
                  <span>{row.text}</span><span className="text-slate-400">{row.strategy}</span>
                  {row.why && <span className="basis-full text-mini text-slate-400">{row.why}</span>}
                </li>
              ))}
            </ul>
          )}
          <form className="flex flex-wrap items-center gap-2 text-tiny text-slate-300"
            onSubmit={(e) => { e.preventDefault(); if (symbol.trim()) ask(symbol.trim()); }}>
            <label>Another symbol{" "}
              <input value={symbol} onChange={(e) => setSymbol(e.target.value.toUpperCase())} maxLength={20} autoCapitalize="characters" autoComplete="off"
                className="min-h-[32px] w-24 rounded border border-slate-700 bg-slate-900 px-2 text-slate-100" />
            </label>
            <button type="submit" disabled={asking || !symbol.trim()}
              className="min-h-[32px] rounded border border-slate-600 px-3 text-slate-100 hover:bg-slate-800 disabled:opacity-60 cursor-pointer">Why not?</button>
          </form>
          {answer.why_not && (
            <ul aria-label={`Why not ${answer.why_not.symbol}`} className="text-tiny text-slate-200">
              {answer.why_not.lines.map((line) => (
                <li key={line.strategy}><span className="font-semibold">{answer.why_not?.symbol}</span>{line.strategy && `, ${line.strategy}`}: {line.text}</li>
              ))}
            </ul>
          )}
          {answer.notes.map((line) => <p key={line} className="text-tiny text-amber-300">{line}</p>)}
          <p className="text-mini text-slate-400">
            Prices to {answer.prices_to}, account read {age(answer.read_at)} ({fmtTime(answer.read_at)}).
            {answer.stops > 0 && ` It also sets ${answer.stops} ${answer.stops === 1 ? "stop or target" : "stops and targets"}.`}
          </p>
        </>
      )}
    </section>
  );
}
