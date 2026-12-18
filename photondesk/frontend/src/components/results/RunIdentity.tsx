// One quiet line saying exactly which run this is and what made it. A fact the
// run did not save is left out.

import { useState } from "react";
import { Clipboard } from "lucide-react";
import type { RtsRunData, RunResult } from "@/types/run";

const SHORT = 8;

/** What a script run saves about its own making; older runs lack some of it. */
type RtsIdentity = RtsRunData & { photontest_version?: string | null; resolved_source_sha256?: string | null };

export default function RunIdentity({ run }: { run: RunResult }) {
  const [copyState, setCopyState] = useState<{ runId: string; text: string } | null>(null);
  const rts = run.rts as RtsIdentity | null | undefined;
  const software = run.receipt?.software as { photontest_version?: string } | undefined;
  const version = rts?.photontest_version ?? software?.photontest_version;
  const core = rts?.core_path;
  const fallback = rts?.core_fallback?.reason;
  const script = rts?.resolved_source_sha256;

  const copy = async () => {
    const text = [
      `Run: ${run.id}`,
      version && `PhotonTest: ${version}`,
      core && `Core: ${core}`,
      fallback && `Fallback: ${fallback}`,
      script && `Script SHA-256: ${script}`,
    ].filter(Boolean).join("\n");
    try {
      await navigator.clipboard.writeText(text);
      setCopyState({ runId: run.id, text: "Copied" });
    } catch {
      setCopyState({ runId: run.id, text: "Could not copy" });
    }
  };

  return (
    <div
      className="flex flex-shrink-0 flex-wrap items-center gap-x-2 px-3 py-1 text-mini text-slate-500 border-b border-slate-800"
      data-testid="run-identity"
    >
      <span title={run.id}>Run <span className="font-mono">{run.id.slice(0, SHORT)}</span></span>
      {version && <span>PhotonTest {version}</span>}
      {(core || fallback) && (
        <span data-testid="rts-core-result">
          {core && `Core: ${core}`}
          {fallback && <span className="text-amber-300">{core && " · "}Fallback: {fallback}</span>}
        </span>
      )}
      {script && <span title={script}>Script <span className="font-mono">{script.slice(0, SHORT)}</span></span>}
      <button
        type="button"
        onClick={() => void copy()}
        title="Copy these facts in full"
        className="inline-flex items-center gap-1 hover:text-slate-300 cursor-pointer"
      >
        <Clipboard size={11} aria-hidden="true" />
        <span aria-live="polite">{copyState?.runId === run.id ? copyState.text : "Copy"}</span>
      </button>
    </div>
  );
}
