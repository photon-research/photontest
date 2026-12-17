import { useEffect, useState } from "react";

import { useLiveStore } from "@/stores/liveStore";
import { errorText } from "./liveFormat";
import type {
  DeploymentCreateInput,
  DeploymentDetail,
  DeploymentUpdateInput,
} from "@/types/live";

interface Props {
  open: boolean;
  onClose: () => void;
  deployment?: DeploymentDetail;
}

const inputClass =
  "w-full rounded border border-slate-700 bg-slate-800 px-2 py-1 text-tiny text-slate-200 placeholder-slate-500 focus:border-indigo-500 focus:outline-none";

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <label className="block text-mini text-slate-400">
      <span className="mb-0.5 block">{label}</span>
      {children}
    </label>
  );
}

export default function DeploymentFormDialog({ open, onClose, deployment }: Props) {
  const createDeployment = useLiveStore((state) => state.createDeployment);
  const updateDeployment = useLiveStore((state) => state.updateDeployment);
  const isEdit = Boolean(deployment);
  const [name, setName] = useState("");
  const [portfolioRef, setPortfolioRef] = useState("");
  const [brokerRef, setBrokerRef] = useState("");
  const [accountRef, setAccountRef] = useState("");
  const [scheduleRule, setScheduleRule] = useState("manual");
  const [mode, setMode] = useState("paper");
  const [allowFillDrivenExits, setAllowFillDrivenExits] = useState(false);
  const [notes, setNotes] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setName(deployment?.name ?? "");
    setPortfolioRef(deployment?.portfolio_ref ?? "");
    setBrokerRef(deployment?.broker_ref ?? "");
    setAccountRef(deployment?.account_ref ?? "");
    setScheduleRule(
      typeof deployment?.schedule_rule === "string"
        ? deployment.schedule_rule
        : deployment?.schedule_rule
          ? JSON.stringify(deployment.schedule_rule)
          : "manual",
    );
    setMode(deployment?.mode ?? "paper");
    setAllowFillDrivenExits(
      deployment?.portfolio_options.allow_fill_driven_exits === true,
    );
    setNotes(deployment?.notes ?? "");
    setError(null);
  }, [open, deployment?.deployment_id]);

  if (!open) return null;

  const save = async () => {
    if (
      !name.trim() ||
      !portfolioRef.trim() ||
      !brokerRef.trim() ||
      !accountRef.trim()
    ) {
      setError("Name, portfolio, broker, and dedicated account are required.");
      return;
    }
    setSaving(true);
    setError(null);
    try {
      const common = {
        name: name.trim(),
        portfolio_ref: portfolioRef.trim(),
        schedule_rule: scheduleRule.trim() || "manual",
        notes,
        portfolio_options: {
          ...(deployment?.portfolio_options ?? {}),
          allow_fill_driven_exits: allowFillDrivenExits,
        },
      };
      if (deployment) {
        const update: DeploymentUpdateInput = common;
        await updateDeployment(deployment.deployment_id, update);
      } else {
        const create: DeploymentCreateInput = {
          ...common,
          broker_ref: brokerRef.trim(),
          account_ref: accountRef.trim(),
          mode,
        };
        await createDeployment(create);
      }
      onClose();
    } catch (reason) {
      setError(errorText(reason));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50"
      onClick={onClose}
      onKeyDown={(event) => event.key === "Escape" && onClose()}
    >
      <div
        className="w-[480px] max-h-[80vh] overflow-y-auto rounded-lg border border-slate-700 bg-slate-900 p-4 shadow-xl"
        onClick={(event) => event.stopPropagation()}
      >
        <h2 className="mb-3 text-cozy font-semibold text-slate-200">
          {isEdit ? "Edit deployment" : "New dedicated-account deployment"}
        </h2>
        <div className="space-y-3">
          <Field label="Name *">
            <input className={inputClass} value={name} onChange={(event) => setName(event.target.value)} />
          </Field>
          <Field label="Portfolio ref *">
            <input className={inputClass} value={portfolioRef} onChange={(event) => setPortfolioRef(event.target.value)} />
          </Field>
          <div className="grid grid-cols-2 gap-3">
            <Field label="Broker ref *">
              <input className={inputClass} value={brokerRef} disabled={isEdit} onChange={(event) => setBrokerRef(event.target.value)} />
            </Field>
            <Field label="Dedicated account ref *">
              <input className={inputClass} value={accountRef} disabled={isEdit} onChange={(event) => setAccountRef(event.target.value)} />
            </Field>
          </div>
          <Field label="Schedule">
            <input className={inputClass} value={scheduleRule} onChange={(event) => setScheduleRule(event.target.value)} />
          </Field>
          <Field label="Environment">
            <select className={inputClass} value={mode} disabled={isEdit} onChange={(event) => setMode(event.target.value)}>
              <option value="paper">paper/demo</option>
              <option value="live">live</option>
            </select>
          </Field>
          <label className="flex items-start gap-2 rounded border border-slate-800 bg-slate-950/40 p-2 text-mini text-slate-300">
            <input
              type="checkbox"
              checked={allowFillDrivenExits}
              onChange={(event) => setAllowFillDrivenExits(event.target.checked)}
            />
            <span>
              Allow fill-driven exits. Leave off unless a strategy has immediate
              fill-priced TP/SL and this broker profile is supported.
            </span>
          </label>
          <Field label="Notes">
            <textarea className={`${inputClass} resize-none`} rows={2} value={notes} onChange={(event) => setNotes(event.target.value)} />
          </Field>
          <div className="rounded border border-indigo-500/25 bg-indigo-500/10 p-2 text-mini text-indigo-100">
            This deployment exclusively owns the named broker account. Multiple
            strategies and sleeves belong inside this one portfolio.
          </div>
          {error ? <div className="text-mini text-red-400">{error}</div> : null}
          <div className="flex justify-end gap-2 pt-1">
            <button type="button" onClick={onClose} className="rounded px-3 py-1 text-tiny text-slate-400 hover:text-slate-200">Cancel</button>
            <button type="button" disabled={saving} onClick={save} className="rounded bg-indigo-600 px-3 py-1 text-tiny text-white hover:bg-indigo-500 disabled:opacity-50">
              {saving ? "Saving…" : isEdit ? "Save" : "Create disabled"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
