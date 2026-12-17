// frontend/src/components/live/DeploymentList.tsx
import { useState } from "react";
import { RefreshCw } from "lucide-react";
import { useLiveStore } from "@/stores/liveStore";
import DeploymentFormDialog from "./DeploymentFormDialog";
import { LevelBadge, fmtTime } from "./liveFormat";

const STATE_DOTS: Record<string, string> = {
  active: "bg-green-400",
  disabled: "bg-slate-600",
  halted: "bg-red-400",
};

export default function DeploymentList() {
  const deployments = useLiveStore((s) => s.deployments);
  const selectedId = useLiveStore((s) => s.selectedDeploymentId);
  const selectDeployment = useLiveStore((s) => s.selectDeployment);
  const fetchDeployments = useLiveStore((s) => s.fetchDeployments);
  const showDisabled = useLiveStore((s) => s.showDisabled);
  const setShowDisabled = useLiveStore((s) => s.setShowDisabled);
  // Disabled deployments are hidden by default; the selected one always shows.
  const shown = showDisabled ? deployments
    : deployments.filter((d) => d.state !== "disabled" || d.deployment_id === selectedId);
  const hidden = deployments.length - shown.length;
  const [showCreate, setShowCreate] = useState(false);

  return (
    <div className="flex flex-col h-full">
      <div className="px-2 pt-2 pb-1 flex justify-between items-center">
        <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Deployments</h3>
        <button onClick={() => fetchDeployments()} className="text-slate-500 hover:text-slate-300 cursor-pointer inline-flex" title="Refresh deployments" aria-label="Refresh deployments"><RefreshCw size={12} /></button>
      </div>
      <div className="flex-1 overflow-y-auto px-1">
        {shown.length === 0 ? (
          <div className="text-mini text-slate-500 text-center py-4">No {deployments.length ? "enabled " : ""}deployments</div>
        ) : (
          shown.map((d) => (
            <div
              key={d.deployment_id}
              onClick={() => selectDeployment(d.deployment_id)}
              className={`px-2 py-1.5 rounded cursor-pointer mb-0.5 ${
                selectedId === d.deployment_id
                  ? "bg-indigo-600/30 border border-indigo-500/40"
                  : "hover:bg-slate-800"
              }`}
            >
              <div className="flex items-center gap-1.5">
                <span className={`w-2 h-2 rounded-full flex-shrink-0 ${STATE_DOTS[d.state] ?? "bg-slate-600"}`} />
                <span className="text-tiny text-slate-300 truncate">{d.name}</span>
              </div>
              <div className="text-micro text-slate-500 ml-3.5">
                {d.mode} · {d.broker_ref}{d.execution_path === "engine" ? " · engine" : ""}
              </div>
              {(d.level || d.next_cycle_due_at || d.last_run_at) && (
                <div className="ml-3.5 mt-0.5 space-y-0.5 text-micro text-slate-500">
                  {d.level && <LevelBadge level={d.level} />}
                  {d.last_run_at && <div>last {fmtTime(d.last_run_at)}</div>}
                  {d.next_cycle_due_at && <div>next {fmtTime(d.next_cycle_due_at)}</div>}
                </div>
              )}
              {d.mode === "live" ? (
                <div className="mt-1 ml-3.5 inline-flex rounded bg-red-600 px-1.5 py-0.5 text-micro font-semibold text-white">
                  LIVE — REAL MONEY
                </div>
              ) : null}
            </div>
          ))
        )}
      </div>
      {(hidden > 0 || showDisabled) && (
        <label className="flex items-center gap-1 px-2 py-1 text-micro text-slate-500 cursor-pointer">
          <input type="checkbox" checked={showDisabled} onChange={(e) => setShowDisabled(e.target.checked)} />
          Show disabled{hidden > 0 ? ` (${hidden})` : ""}
        </label>
      )}
      <div className="p-2 border-t border-slate-800">
        <button
          onClick={() => setShowCreate(true)}
          className="w-full bg-indigo-500 text-white text-center py-1.5 rounded text-tiny font-medium hover:bg-indigo-400 cursor-pointer"
        >
          + New Deployment
        </button>
      </div>
      <DeploymentFormDialog open={showCreate} onClose={() => setShowCreate(false)} />
    </div>
  );
}
