// Confirmation for a live operator action (halt, enable, disable). The reason
// goes to the daemon's operator audit log with actor "photondesk"; a daemon
// refusal (e.g. kill switch active) is shown here instead of being swallowed.

import { useEffect, useState } from "react";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { validateDeployment } from "@/api/live";
import type { DeploymentCheck } from "@/types/live";
import { Problems, ScriptTrades } from "./CheckList";
import { errorText, isBusy } from "./liveFormat";

export type OperatorAction = "halt" | "enable" | "disable";

const COPY: Record<OperatorAction, { title: string; label: string; message: string; danger: boolean }> = {
  halt: {
    title: "Halt deployment",
    label: "Halt",
    message:
      "The book stops: no new orders and no planned exits. Its stops at the broker stay, and a position that cannot have one is closed. Enable starts it again.",
    danger: true,
  },
  enable: {
    title: "Enable deployment",
    label: "Enable",
    message:
      "This book trades this account alone. PhotonLive checks everything first, then sends its orders on schedule. After a stop at the loss limit, it goes on from the equity of now.",
    danger: false,
  },
  disable: {
    title: "Disable deployment",
    label: "Disable",
    message: "Ordinary orders are cancelled and confirmed; valid position-bound exits stay.",
    danger: true,
  },
};

interface Props {
  action: OperatorAction | null;
  /** e.g. "Crypto daily · binance_demo / acct-1" */
  target: string;
  live?: boolean;
  /** The deployment when it runs a script: its first start shows what it would trade and starts exactly that. */
  scriptId?: string;
  onConfirm: (action: OperatorAction, reason: string, fingerprint?: string) => Promise<void>;
  onClose: () => void;
}

export default function OperatorActionDialog({ action, target, live, scriptId, onConfirm, onClose }: Props) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [check, setCheck] = useState<DeploymentCheck | null>(null);
  const reads = action === "enable" && scriptId ? scriptId : null;

  useEffect(() => {
    setReason("");
    setError(null);
    setBusy(false);
    setCheck(null);
    if (!reads) return;
    let closed = false;
    validateDeployment(reads)
      .then((answer) => { if (!closed) setCheck(answer); })
      .catch((e) => { if (!closed) setError(isBusy(e) ? errorText(e) : `The daemon refused: ${errorText(e)}`); });
    return () => { closed = true; };
  }, [action, reads]);

  if (!action) return null;
  const copy = COPY[action];
  const starts = check?.script?.trades ? check.script : null; // a saved version starts again as it was approved
  const realMoney = live && action === "enable";

  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm(action, reason.trim(), starts?.fingerprint);
      onClose();
    } catch (e) {
      setError(isBusy(e) ? errorText(e) : `The daemon refused: ${errorText(e)}`);
      setBusy(false);
      if (reads) setCheck(null); // the list read is spent: close, and Enable shows the new one
    }
  };

  return (
    <ConfirmDialog
      open
      title={realMoney ? "Enable LIVE deployment" : copy.title}
      message={`${target}. ${realMoney ? "REAL orders on the dedicated account. " : ""}${copy.message}`}
      confirmLabel={busy ? "Working…" : realMoney ? "Enable LIVE trading" : starts ? "Start on paper" : copy.label}
      danger={copy.danger || realMoney}
      confirmDisabled={busy || (reads !== null && (!check || check.problems.length > 0))}
      wide={reads !== null}
      onConfirm={confirm}
      onCancel={onClose}
    >
      {reads && !check && !error && <div role="status" className="mb-3 text-mini text-slate-300">Reading the script and its prices. This can take a minute.</div>}
      {check && check.problems.length > 0 && <Problems rows={check.problems} />}
      {starts && check && check.problems.length === 0 && <ScriptTrades check={check} />}
      {busy && action === "enable" && <div role="status" className="mb-3 text-mini text-slate-300">Starting, this can take a minute.</div>}
      <label className="block text-mini text-slate-400 mb-1" htmlFor="operator-reason">
        Reason (saved in the operator audit log)
      </label>
      <textarea
        id="operator-reason"
        value={reason}
        onChange={(e) => setReason(e.target.value)}
        rows={2}
        maxLength={500}
        placeholder="Why, in a few words"
        className="w-full mb-3 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-mini text-slate-200 focus:outline-none focus:border-indigo-500"
      />
      {error && (
        <div role="alert" className="mb-3 rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-mini text-red-200 whitespace-pre-line">
          {error}
        </div>
      )}
    </ConfirmDialog>
  );
}
