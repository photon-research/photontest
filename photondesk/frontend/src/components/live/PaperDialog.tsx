// "Paper trade this": whether the tested script can trade on the paper account, and its deployment, not started.
// Every sentence about the script and the account is the daemon's; the start is Enable on the deployment's page.

import { useCallback, useEffect, useState } from "react";
import { ApiError } from "@/api/client";
import { preparePaper } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { liveInstalled } from "@/hooks/useLiveInstalled";
import type { PaperAnswer } from "@/types/live";
import { Problems, ScriptTrades } from "./CheckList";
import { errorText } from "./liveFormat";

const START = "photontest-live start --config configs/paper.yaml";

interface Props {
  sessionId: string;
  /** The script's file: a problem in it links to its line. */
  path: string;
  onClose: () => void;
}

export default function PaperDialog({ sessionId, path, onClose }: Props) {
  const [answer, setAnswer] = useState<PaperAnswer | null>(null);
  const [failed, setFailed] = useState<unknown>(null);
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState(true);

  const ask = useCallback(async (create: boolean) => {
    setBusy(true);
    setFailed(null);
    try {
      if (!(await liveInstalled())) return setMissing(true);
      const next = await preparePaper(sessionId, create);
      setAnswer(next);
      if (next.deployment_id) {
        window.dispatchEvent(new CustomEvent("photondesk:open-deployment", { detail: next.deployment_id }));
        onClose();
      }
    } catch (e) {
      setAnswer(null);
      setFailed(e);
    } finally {
      setBusy(false);
    }
  }, [sessionId, onClose]);
  useEffect(() => { void ask(false); }, [ask]);

  const toLine = (where: string) => {
    const [file, line] = where.split(":");
    if (!Number(line) || file !== path.split(/[\\/]/).pop()) return undefined; // an Include, the account, a setting
    return () => {
      const at = { sessionId, line: Number(line), col: 1, end_line: Number(line), end_col: 1 };
      window.dispatchEvent(new CustomEvent("photondesk:rts-jump", { detail: at }));
      onClose();
    };
  };

  const status = failed instanceof ApiError ? failed.status : null;
  const fine = answer !== null && answer.problems.length === 0;
  const message = missing ? "Paper trading needs PhotonLive Pro, a separate product. It runs on Linux."
    : busy ? "Reading the script, the account and the prices. This can take a minute."
    : status === 503 ? "PhotonLive is not running. Start it, then try again:"
    : status === 401 ? "PhotonLive runs, but does not know this app. Start PhotonDesk with the same PHOTONTEST_LIVE_API_TOKEN."
    : failed ? errorText(failed)
    : fine ? `Yes, on the paper account ${answer.account?.account_id}. It buys and sells at the New York open, on Yahoo's daily prices.`
    : "Not yet. Fix these first:";
  return (
    <ConfirmDialog
      open
      wide
      title="Can this script trade on paper?"
      message={message}
      confirmLabel={fine ? "Create it, not started" : "Try again"}
      confirmDisabled={busy}
      onConfirm={missing ? undefined : () => { void ask(fine); }}
      onCancel={onClose}
    >
      {missing && (
        <div className="mb-3 space-y-2 text-mini text-slate-300">
          <a href="https://photonresearch.dev" target="_blank" rel="noopener noreferrer" className="text-indigo-300 underline">photonresearch.dev</a>
          <p>Here you can use Orders, beside this button: it writes tomorrow&apos;s order list.</p>
        </div>
      )}
      {!busy && status === 503 && <pre className="mb-3 select-all rounded bg-slate-900 px-2 py-1 text-mini text-slate-200">{START}</pre>}
      {!busy && answer && (fine ? <ScriptTrades check={answer} /> : <Problems rows={answer.problems} link={toLine} />)}
    </ConfirmDialog>
  );
}
