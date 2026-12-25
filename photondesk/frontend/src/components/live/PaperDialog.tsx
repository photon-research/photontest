// "Paper trade this": whether the tested script can trade on the paper account, and its deployment, not started.
// Every sentence about the script and the account is the daemon's; the start is Enable on the deployment's page.
// Without PhotonLive Pro the answer is that of the free check, about the script alone.

import { useCallback, useEffect, useState } from "react";
import { ApiError } from "@/api/client";
import { checkForLive, preparePaper } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { liveInstalled } from "@/hooks/useLiveInstalled";
import type { PaperAnswer } from "@/types/live";
import { Problems, ScriptTrades } from "./CheckList";
import { errorText } from "./liveFormat";

const START = "photontest-live setup   # once: asks for your paper keys\nphotontest-live start";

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

  const ask = useCallback(async (create: boolean, digest?: string) => {
    setBusy(true);
    setFailed(null);
    try {
      if (!(await liveInstalled())) {
        setMissing(true);
        return setAnswer({ ...(await checkForLive(sessionId)), warnings: [], deployment_id: null });
      }
      const next = await preparePaper(sessionId, create, digest);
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
  const message = busy ? "Reading the script, the account and the prices. This can take a minute."
    : status === 503 ? "PhotonLive does not answer. Start it, or open the connection to its server, then try again:"
    : status === 401 ? "PhotonLive runs, but does not know this app. Start PhotonDesk with the same PHOTONTEST_LIVE_API_TOKEN."
    : failed ? errorText(failed)
    : fine && missing ? "Live can read this script. A start still tests it on today's prices and looks at the account."
    : fine && answer.alone ? "Live can read this script. PhotonLive does not answer yet. Start it, then try again:"
    : fine && answer.digest ? "It runs already, and this text is another one. Positions stay. This is what changes:"
    : fine && answer.script?.changes ? "It waits, not started, and this text is another one. This is what changes:"
    : fine ? `Yes, on the paper account ${answer.account?.account_id}. It buys and sells at the New York open, on Yahoo's daily prices.`
    : "Not yet. Fix these first:";
  return (
    <ConfirmDialog
      open
      wide
      title={answer?.script?.changes ? "Send the new version of this script?" : "Can this script trade on paper?"}
      message={message}
      confirmLabel={!fine || answer.alone ? "Try again" : answer.digest ? "Approve and send it" : answer.script?.changes ? "Send it, not started" : "Create it, not started"}
      confirmDisabled={busy}
      onConfirm={missing ? undefined : () => { void ask(fine && !answer.alone, fine ? answer.digest : undefined); }}
      onCancel={onClose}
    >
      {!busy && (status === 503 || (fine && answer.alone)) && <pre className="mb-3 select-all rounded bg-slate-900 px-2 py-1 text-mini text-slate-200">{START}</pre>}
      {!busy && answer && (fine ? <ScriptTrades check={answer} /> : <Problems rows={answer.problems} link={toLine} />)}
      {!busy && missing && (
        <div className="mb-3 space-y-2 text-mini text-slate-300">
          <p>Paper trading needs PhotonLive Pro, a separate product. It runs on Linux.</p>
          <a href="https://photonresearch.dev" target="_blank" rel="noopener noreferrer" className="text-indigo-300 underline">photonresearch.dev</a>
          <p>Here you can use Orders, beside this button: it writes tomorrow&apos;s order list.</p>
        </div>
      )}
    </ConfirmDialog>
  );
}
