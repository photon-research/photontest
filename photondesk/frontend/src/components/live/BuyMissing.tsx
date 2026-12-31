// A running script that holds less than its test does, as after missed buys: what is missing, and one yes to buy it at the next
// open. Asked once when it shows; nothing shows when nothing is missing or nobody can tell.

import { useEffect, useState } from "react";
import { buyMissing } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import type { LiveScript, TradeAnswer } from "@/types/live";
import { PLAIN, RealMoney, errorText, sharesText, usd } from "./liveFormat";

export default function BuyMissing({ script, daemon }: { script: LiveScript; daemon: string }) {
  const { name, account } = script;
  const real = script.kind === "real";
  const [answer, setAnswer] = useState<TradeAnswer | null>(null);
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [done, setDone] = useState(false);
  useEffect(() => {
    let current = true;
    buyMissing({ name, account }, daemon).then((said) => { if (!current) return; setAnswer(said); setDone(!!said.started); }, () => {});
    return () => { current = false; };
  }, [name, account, daemon]);

  if (done) return <p role="status" className="text-snug text-slate-300">It buys at the next open what its test holds.</p>;
  if (!answer?.digest || answer.problems.length || !answer.test_holds?.length) return null;
  const buy = async () => {
    setBusy(true);
    setError(null);
    try {
      const said = await buyMissing({ name, account }, daemon, { digest: answer.digest!, money: answer.money ?? undefined });
      if (said.started) setDone(true);
      else setError(said.problems.map((row) => `${row.problem} ${row.fix}`).join("\n") || "Nothing was changed. Try again.");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return (
    <div className="flex flex-wrap items-center gap-3 text-snug text-slate-300">
      <span>Its test holds {sharesText(answer.test_holds)}, and this script does not.</span>
      <button type="button" className={PLAIN} onClick={() => { setError(null); setOpen(true); }}>Buy what is missing</button>
      <ConfirmDialog open={open} large red={real} danger={real} working={busy} title={`Buy what ${name} is missing?`} message={answer.changes?.join("\n") ?? ""}
        confirmLabel={busy ? "Working…" : "Buy at the next open"} confirmDisabled={busy} onConfirm={() => void buy()} onCancel={() => { if (!busy) setOpen(false); }}>
        {real && <p className="mb-3"><RealMoney /> Its money: {usd(answer.money)}</p>}
        {error && <p role="alert" className="mb-3 whitespace-pre-line text-snug text-red-300">{error}</p>}
      </ConfirmDialog>
    </div>
  );
}
