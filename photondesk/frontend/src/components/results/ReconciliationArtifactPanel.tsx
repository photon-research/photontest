import { useState } from "react";
import {
  getRatchetArtifact,
  getReconciliationArtifact,
} from "@/api/realtest";
import type { RatchetArtifact, ReconciliationArtifact } from "@/api/realtest";

type AnyRecord = Record<string, unknown>;

function formatValue(value: unknown): string {
  if (value === undefined || value === null || value === "") return "-";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function statusClass(status: string): string {
  if (status === "matched") return "bg-emerald-500/10 text-emerald-300";
  if (status === "mismatched" || status === "blocked") return "bg-amber-500/10 text-amber-300";
  return "bg-slate-800 text-slate-400";
}

interface Props {
  initialReconciliationPath?: string;
  initialRatchetPath?: string;
}

export default function ReconciliationArtifactPanel({
  initialReconciliationPath = "",
  initialRatchetPath = "",
}: Props) {
  const [reconciliationPath, setReconciliationPath] = useState(initialReconciliationPath);
  const [ratchetPath, setRatchetPath] = useState(initialRatchetPath);
  const [reconciliation, setReconciliation] = useState<ReconciliationArtifact | null>(null);
  const [ratchet, setRatchet] = useState<RatchetArtifact | null>(null);
  const [reconciliationError, setReconciliationError] = useState<string | null>(null);
  const [ratchetError, setRatchetError] = useState<string | null>(null);
  const [loading, setLoading] = useState<"reconciliation" | "ratchet" | null>(null);

  const loadReconciliation = async () => {
    if (!reconciliationPath.trim()) return;
    setLoading("reconciliation");
    setReconciliationError(null);
    try {
      setReconciliation(await getReconciliationArtifact(reconciliationPath.trim()));
    } catch {
      setReconciliationError("Could not read the reconciliation artifact.");
    } finally {
      setLoading(null);
    }
  };

  const loadRatchet = async () => {
    if (!ratchetPath.trim()) return;
    setLoading("ratchet");
    setRatchetError(null);
    try {
      setRatchet(await getRatchetArtifact(ratchetPath.trim()));
    } catch {
      setRatchetError("Could not read the ratchet artifact.");
    } finally {
      setLoading(null);
    }
  };

  return (
    <div className="h-full overflow-y-auto p-3">
      <div className="flex items-center gap-2">
        <h2 className="text-sm font-medium text-slate-200">Reconciliation artifacts</h2>
        <span className="rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-mini text-slate-400">read only</span>
      </div>
      <p className="mt-1 max-w-3xl text-tiny text-slate-500">
        This view reads existing recon and ratchet JSON outputs. It adds artifact evidence and identity to the
        run view; it does not rerun the RealTest audit, read live deployment state, or recompute reconciliation.
      </p>

      <div className="mt-3 grid gap-3 xl:grid-cols-2">
        <section className="rounded border border-slate-800 bg-slate-950/30 p-3" aria-label="Reconciliation artifact">
          <label className="text-tiny font-medium text-slate-400" htmlFor="reconciliation-artifact-path">
            Reconciliation artifact path
          </label>
          <div className="mt-1 flex gap-2">
            <input
              id="reconciliation-artifact-path"
              value={reconciliationPath}
              onChange={(event) => setReconciliationPath(event.target.value)}
              placeholder="reconciliation.json"
              className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-tiny text-slate-200 outline-none focus:border-indigo-500"
            />
            <button
              type="button"
              onClick={() => void loadReconciliation()}
              disabled={!reconciliationPath.trim() || loading !== null}
              className="rounded border border-slate-700 px-2 py-1 text-tiny text-slate-300 hover:border-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading === "reconciliation" ? "Loading..." : "Load"}
            </button>
          </div>
          {reconciliationError && <p className="mt-2 text-tiny text-amber-300">{reconciliationError}</p>}
          {reconciliation && <ReconciliationSummary artifact={reconciliation} />}
        </section>

        <section className="rounded border border-slate-800 bg-slate-950/30 p-3" aria-label="Ratchet artifact">
          <label className="text-tiny font-medium text-slate-400" htmlFor="ratchet-artifact-path">
            Ratchet artifact path
          </label>
          <div className="mt-1 flex gap-2">
            <input
              id="ratchet-artifact-path"
              value={ratchetPath}
              onChange={(event) => setRatchetPath(event.target.value)}
              placeholder="RECON_RATCHET_BASELINE.json"
              className="min-w-0 flex-1 rounded border border-slate-700 bg-slate-900 px-2 py-1 text-tiny text-slate-200 outline-none focus:border-indigo-500"
            />
            <button
              type="button"
              onClick={() => void loadRatchet()}
              disabled={!ratchetPath.trim() || loading !== null}
              className="rounded border border-slate-700 px-2 py-1 text-tiny text-slate-300 hover:border-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading === "ratchet" ? "Loading..." : "Load"}
            </button>
          </div>
          {ratchetError && <p className="mt-2 text-tiny text-amber-300">{ratchetError}</p>}
          {ratchet && <RatchetSummary artifact={ratchet} />}
        </section>
      </div>
    </div>
  );
}

function ReconciliationSummary({ artifact }: { artifact: ReconciliationArtifact }) {
  return (
    <div className="mt-3 space-y-3 text-tiny">
      <div className="flex items-center gap-2">
        <span className={`rounded px-1.5 py-0.5 ${statusClass(artifact.status)}`}>{artifact.status}</span>
        <span className="text-slate-400">{artifact.case_id}</span>
      </div>
      <div>
        <h3 className="font-medium text-slate-300">Mismatch buckets</h3>
        <div className="mt-1 grid gap-x-3 gap-y-1 sm:grid-cols-2">
          {Object.entries(artifact.mismatch_buckets).map(([bucket, count]) => (
            <div key={bucket} className="flex justify-between gap-2">
              <span className="truncate font-mono text-slate-500" title={bucket}>{bucket}</span>
              <span className="text-slate-300">{formatValue(count)}</span>
            </div>
          ))}
        </div>
      </div>
      <div>
        <h3 className="font-medium text-slate-300">Artifact evidence</h3>
        {artifact.mismatches.length === 0 ? (
          <p className="mt-1 text-slate-500">No mismatch rows in the stored artifact.</p>
        ) : (
          <div className="mt-1 space-y-1">
            {artifact.mismatches.map((mismatch, index) => (
              <div key={`${String(mismatch.field)}-${index}`} className="rounded border border-slate-800 p-2">
                <div className="flex justify-between gap-2 text-slate-300">
                  <span>{formatValue(mismatch.field)}</span>
                  <span className="text-slate-500">{formatValue(mismatch.bucket)}</span>
                </div>
                <div className="mt-1 text-slate-500">
                  RT: {formatValue(mismatch.realtest_value)}; PT: {formatValue(mismatch.photontest_value)}
                </div>
                <div className="mt-1 text-slate-400">Next: {formatValue(mismatch.next_action)}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function RatchetSummary({ artifact }: { artifact: RatchetArtifact }) {
  const counts = artifact.counts as AnyRecord;
  const economics = artifact.economics as AnyRecord;
  return (
    <div className="mt-3 space-y-3 text-tiny">
      <div className="flex items-center gap-2">
        <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-300">{artifact.schema}</span>
        <span className="text-slate-500">stored ratchet receipt</span>
      </div>
      <div>
        <h3 className="font-medium text-slate-300">Row comparison</h3>
        <dl className="mt-1 grid grid-cols-2 gap-x-3 gap-y-1">
          {([[
            "Both", counts.both
          ], [
            "RealTest only", counts.rt_only
          ], [
            "PhotonTest only", counts.pt_only
          ], [
            "Match rate", counts.match_rate
          ]] as Array<[string, unknown]>).map(([label, value]) => (
            <div key={String(label)} className="flex justify-between gap-2">
              <dt className="text-slate-500">{label}</dt><dd className="text-slate-300">{formatValue(value)}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div>
        <h3 className="font-medium text-slate-300">Economics</h3>
        <dl className="mt-1 grid grid-cols-2 gap-x-3 gap-y-1">
          {([[
            "RT trades", economics.rt_trades
          ], [
            "PT trades", economics.pt_trades
          ], [
            "RT total PnL", economics.rt_total_pnl
          ], [
            "PT total PnL", economics.pt_total_pnl
          ]] as Array<[string, unknown]>).map(([label, value]) => (
            <div key={String(label)} className="flex justify-between gap-2">
              <dt className="text-slate-500">{label}</dt><dd className="text-slate-300">{formatValue(value)}</dd>
            </div>
          ))}
        </dl>
      </div>
      <div>
        <h3 className="font-medium text-slate-300">Sealed identity</h3>
        <dl className="mt-1 space-y-1">
          <div className="flex justify-between gap-2"><dt className="text-slate-500">Source commit</dt><dd className="max-w-[70%] truncate font-mono text-slate-300">{formatValue(artifact.source_commit ?? artifact.commit)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-slate-500">Harness digest</dt><dd className="max-w-[70%] truncate font-mono text-slate-300">{formatValue(artifact.harness_sha256)}</dd></div>
          <div className="flex justify-between gap-2"><dt className="text-slate-500">Inputs</dt><dd className="text-slate-300">{artifact.inputs.length}</dd></div>
        </dl>
      </div>
    </div>
  );
}
