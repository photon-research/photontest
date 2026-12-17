// Confirmation for a live operator action (halt, enable, disable). The reason
// goes to the daemon's operator audit log with actor "photondesk"; a daemon
// refusal (e.g. kill switch active) is shown here instead of being swallowed.

import { useEffect, useState } from "react";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { errorText } from "./liveFormat";

export type OperatorAction = "halt" | "enable" | "disable";

const COPY: Record<OperatorAction, { title: string; label: string; message: string; danger: boolean }> = {
  halt: {
    title: "Halt deployment",
    label: "Halt",
    message:
      "Scheduled model execution stops. Required reduce-only stops stay working; flatten stays available. Resume with Enable.",
    danger: true,
  },
  enable: {
    title: "Enable deployment",
    label: "Enable",
    message:
      "The daemon runs its full safety check first, then scheduled orders go to the dedicated account. Enabling after a loss-limit halt acknowledges the current equity.",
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
  onConfirm: (action: OperatorAction, reason: string) => Promise<void>;
  onClose: () => void;
}

export default function OperatorActionDialog({ action, target, live, onConfirm, onClose }: Props) {
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setReason("");
    setError(null);
    setBusy(false);
  }, [action]);

  if (!action) return null;
  const copy = COPY[action];
  const realMoney = live && action === "enable";

  const confirm = async () => {
    setBusy(true);
    setError(null);
    try {
      await onConfirm(action, reason.trim());
      onClose();
    } catch (e) {
      setError(errorText(e));
      setBusy(false);
    }
  };

  return (
    <ConfirmDialog
      open
      title={realMoney ? "Enable LIVE deployment" : copy.title}
      message={`${target}. ${realMoney ? "REAL orders on the dedicated account. " : ""}${copy.message}`}
      confirmLabel={busy ? "Working…" : realMoney ? "Enable LIVE trading" : copy.label}
      danger={copy.danger || realMoney}
      confirmDisabled={busy}
      onConfirm={confirm}
      onCancel={onClose}
    >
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
        <div role="alert" className="mb-3 rounded border border-red-500/30 bg-red-500/10 px-2 py-1 text-mini text-red-200">
          The daemon refused: {error}
        </div>
      )}
    </ConfirmDialog>
  );
}
