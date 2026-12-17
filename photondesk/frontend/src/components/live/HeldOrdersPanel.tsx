// Confirm before send (daemon spec A11): the orders one run holds for the operator's yes.
// The whole list goes or nothing does; orders that add exposure can be lowered or dropped
// first (never raised). The daemon refuses a list that changed since it was shown.

import { useEffect, useRef, useState } from "react";
import * as api from "@/api/live";
import type { HeldOrderList } from "@/types/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { errorText, fmtTime } from "./liveFormat";

interface Props {
  deploymentId: string;
  pollIntervalMs?: number;
  live?: boolean;
  onChanged?: () => void;
}

// What the confirm dialog acts on, pinned when it opens: a newer list never takes this yes.
type Pending = { action: "approve" | "reject"; eventId: string; digest: string; edits: Record<string, number> } | null;

export default function HeldOrdersPanel({ deploymentId, pollIntervalMs = 30_000, live, onChanged }: Props) {
  const [held, setHeld] = useState<HeldOrderList | null>(null);
  const [quantities, setQuantities] = useState<Record<string, string>>({});
  const [pending, setPending] = useState<Pending>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const load = useRef<() => void>(() => {});
  const pinned = useRef<Pending>(null);
  pinned.current = pending;

  useEffect(() => {
    load.current = () => {
      if (pinned.current) return; // the open dialog keeps the list it shows
      api.getHeldOrders(deploymentId)
        .then((rows) => {
          if (pinned.current) return;
          const next = rows.find((row) => row.approvable) ?? null;
          setHeld((current) => {
            if (current?.digest !== next?.digest) setQuantities({});
            return next;
          });
        })
        .catch(() => { if (!pinned.current) setHeld(null); }); // no daemon or no held lists: nothing to show
    };
    load.current();
    const timer = setInterval(() => load.current(), pollIntervalMs);
    return () => clearInterval(timer);
  }, [deploymentId, pollIntervalMs]);

  if (!held) return notice ? <div role="status" className="text-mini text-slate-400">{notice}</div> : null;

  const edits: Record<string, number> = {};
  let invalid = false;
  for (const item of held.items) {
    const text = quantities[item.id];
    if (!item.editable || text === undefined || text === "") continue;
    const value = Number(text);
    if (!Number.isFinite(value) || value < 0 || value > item.quantity) invalid = true;
    else if (value !== item.quantity) edits[item.id] = value;
  }
  const changes = Object.entries(edits).map(([id, value]) => `${id} ${value === 0 ? "dropped" : `to ${value}`}`);

  const act = async () => {
    const chosen = pending;
    if (!chosen) return;
    setError(null);
    try {
      if (chosen.action === "approve") {
        const result = await api.approveHeldOrders(deploymentId, chosen.eventId, chosen.digest, chosen.edits);
        const stale = result.reasons.some((reason) => reason.startsWith("held_orders_stale"));
        setNotice(stale
          ? `Stopped: the account changed after the list was built; ${result.closed_positions} approved reductions had gone out, nothing more was sent. The next run asks again.`
          : `Approved: ${result.outcome}; ${result.submitted_orders} orders and ${result.closed_positions} position reductions sent.`);
      } else {
        await api.rejectHeldOrders(deploymentId, chosen.eventId);
        setNotice("Rejected: nothing of the list was sent.");
      }
      setHeld(null);
      onChanged?.();
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setPending(null);
      load.current();
    }
  };

  return (
    <section aria-label="Orders held for your approval" className="rounded border border-amber-500/40 bg-amber-500/10 p-3 space-y-2">
      <div className="flex items-center gap-2">
        <h3 className="text-mini font-semibold text-amber-200 uppercase tracking-wider">Orders held for your approval</h3>
        <span className="text-micro text-amber-200/80">
          for the {held.event?.execution_boundary ?? "open"} · until {fmtTime(held.deadline)} · nothing is sent without your yes
        </span>
      </div>
      {error && <div role="alert" className="text-mini text-red-300">{error}</div>}
      <table className="w-full text-mini text-slate-300">
        <thead className="text-slate-500">
          <tr><th className="text-left">Id</th><th className="text-left">Side</th><th className="text-left">Symbol</th>
            <th className="text-left">Type</th><th className="text-right">Quantity</th><th className="text-left pl-2">Note</th></tr>
        </thead>
        <tbody>
          {held.items.map((item) => (
            <tr key={item.id}>
              <td>{item.id}</td>
              <td>{item.side}</td>
              <td>{item.symbol}</td>
              <td>{item.order_type}{item.limit_price != null ? ` @ ${item.limit_price}` : ""}{item.stop_price != null ? ` stop ${item.stop_price}` : ""}</td>
              <td className="text-right">
                {item.editable ? (
                  <input
                    aria-label={`Quantity for ${item.id}`}
                    type="number" min={0} max={item.quantity} step="any"
                    value={quantities[item.id] ?? String(item.quantity)}
                    onChange={(e) => setQuantities((q) => ({ ...q, [item.id]: e.target.value }))}
                    className="w-24 rounded bg-slate-900 px-1 text-right"
                  />
                ) : item.quantity}
              </td>
              <td className="pl-2 text-slate-500">{item.editable ? "lower, or 0 to drop" : "exit: approve or reject with the list"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {invalid && <div className="text-mini text-red-300">A quantity may only go down, to 0 at least.</div>}
      <div className="flex gap-2 justify-end">
        <button onClick={() => setPending({ action: "reject", eventId: held.event_id, digest: held.digest, edits: {} })}
          className="text-mini text-red-300 hover:text-red-200 cursor-pointer">Reject</button>
        <button onClick={() => setPending({ action: "approve", eventId: held.event_id, digest: held.digest, edits })} disabled={invalid}
          className="text-mini font-semibold text-green-300 hover:text-green-200 disabled:opacity-40 cursor-pointer">Approve and send</button>
      </div>
      <ConfirmDialog
        open={pending !== null}
        title={pending?.action === "approve" ? "Send the held orders" : "Reject the held orders"}
        message={pending?.action === "approve"
          ? `${held.items.length} orders go to the ${live ? "LIVE (real money)" : "paper"} account${changes.length ? `, with ${changes.join(", ")}` : ""}. Refused if the account changed since the list was built.`
          : "Nothing of this list will be sent. The next run builds a new list."}
        confirmLabel={pending?.action === "approve" ? "Send" : "Reject"}
        danger={pending?.action === "reject" || live}
        onConfirm={act}
        onCancel={() => setPending(null)}
      />
    </section>
  );
}
