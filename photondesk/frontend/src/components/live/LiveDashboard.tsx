// frontend/src/components/live/LiveDashboard.tsx
import { useEffect } from "react";
import { useLiveStore } from "@/stores/liveStore";
import DeploymentList from "./DeploymentList";
import DeploymentDetail from "./DeploymentDetail";
import KillSwitchToggle from "./KillSwitchToggle";
import LiveOverview from "./LiveOverview";
import { AlertTriangle } from "lucide-react";

const POLL_INTERVAL_MS = 30_000;

export default function LiveDashboard() {
  const fetchStatus = useLiveStore((s) => s.fetchStatus);
  const fetchDeployments = useLiveStore((s) => s.fetchDeployments);
  const status = useLiveStore((s) => s.status);
  const loading = useLiveStore((s) => s.loading);
  const error = useLiveStore((s) => s.error);
  const selectedId = useLiveStore((s) => s.selectedDeploymentId);
  const linkError = useLiveStore((s) => s.linkError);
  const setLinkError = useLiveStore((s) => s.setLinkError);
  const killSwitchWarning = useLiveStore((s) => s.killSwitchWarning);
  const setKillSwitchWarning = useLiveStore((s) => s.setKillSwitchWarning);
  const daemons = useLiveStore((s) => s.daemons);
  const selectedDaemon = useLiveStore((s) => s.selectedDaemon);
  const view = useLiveStore((s) => s.view);
  const fetchDaemons = useLiveStore((s) => s.fetchDaemons);
  const fetchOverview = useLiveStore((s) => s.fetchOverview);
  const selectDaemon = useLiveStore((s) => s.selectDaemon);
  const setView = useLiveStore((s) => s.setView);

  useEffect(() => {
    fetchDaemons();
    fetchStatus();
    fetchDeployments();

    const timerId = setInterval(() => {
      fetchStatus();
      fetchDeployments();
    }, POLL_INTERVAL_MS);

    return () => clearInterval(timerId);
  }, [fetchDaemons, fetchStatus, fetchDeployments]);

  useEffect(() => {
    if (view !== "overview") return;
    fetchOverview();
    const timerId = setInterval(fetchOverview, POLL_INTERVAL_MS);
    return () => clearInterval(timerId);
  }, [view, fetchOverview]);

  // Overview, then one button per named daemon.
  const switcher = daemons.length > 0 && (
    <div role="tablist" aria-label="Live daemons" className="flex items-center gap-1">
      {[{ key: "overview", label: "Overview" }, ...daemons.map((d) => ({ key: d.name, label: d.name }))].map((item) => {
        const active = item.key === "overview" ? view === "overview" : view === "daemon" && selectedDaemon === item.key;
        return (
          <button
            key={item.key}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => (item.key === "overview" ? setView("overview") : selectDaemon(item.key))}
            className={`px-2 py-0.5 rounded text-mini cursor-pointer ${active ? "bg-indigo-600/40 text-slate-100" : "text-slate-400 hover:bg-slate-800"}`}
          >
            {item.label}
          </button>
        );
      })}
    </div>
  );

  if (view === "overview") {
    return (
      <div data-live-page className="h-full flex flex-col bg-slate-950">
        <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 bg-slate-950 flex-shrink-0">
          <span className="text-tiny font-semibold text-slate-300">Live Trading</span>
          {switcher}
        </div>
        <div className="flex-1 min-h-0"><LiveOverview /></div>
      </div>
    );
  }

  if (!status && !error && loading) {
    return (
      <div className="h-full flex items-center justify-center">
        <span className="text-tiny text-slate-500 animate-pulse">Connecting to live trading...</span>
      </div>
    );
  }

  const killSwitchBanner = killSwitchWarning && (
    <div role="alert" className="flex items-start gap-2 border-b border-red-500/30 bg-red-500/10 px-3 py-2 text-mini text-red-200">
      <span className="flex-1 break-words">{killSwitchWarning}</span>
      <button type="button" onClick={() => setKillSwitchWarning(null)} className="text-red-300 hover:text-red-100 cursor-pointer">Dismiss</button>
    </div>
  );

  if (error || (status && !status.available)) {
    return (
      <div data-live-page className="h-full flex flex-col bg-slate-950">
        {daemons.length > 1 && (
          <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 bg-slate-950 flex-shrink-0">{switcher}</div>
        )}
        {killSwitchBanner}
        <div className="flex-1 flex flex-col items-center justify-center gap-3 p-8">
          <h2 className="text-reg font-semibold text-slate-300">Live Trading Not Available</h2>
          <p className="text-tiny text-slate-500 text-center max-w-md">
            {error
              ? `Could not connect: ${error}`
              : "The PhotonTest live daemon is not reachable or not ready."}
          </p>
          <p className="text-mini text-slate-500 text-center max-w-md">
            Start the dedicated-account daemon, then retry. PhotonDesk never writes its SQLite state directly.
          </p>
          <button
            type="button"
            onClick={() => { fetchStatus(); fetchDeployments(); }}
            className="mt-2 px-3 py-1 text-mini rounded bg-slate-800 text-slate-300 hover:bg-slate-700 cursor-pointer"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  return (
    <div data-live-page className="h-full flex flex-col bg-slate-950">
      {/* Top bar */}
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 bg-slate-950 flex-shrink-0">
        <span className="text-tiny font-semibold text-slate-300">Live Trading</span>
        {switcher}
        <div className="flex-1" />
        {status && (
          <span className="text-mini text-slate-500">
            {status.deployment_count} deployments · {status.alert_count} alerts
          </span>
        )}
        <KillSwitchToggle />
      </div>
      <div className="flex items-start gap-2 border-b border-amber-500/30 bg-amber-500/10 px-3 py-2 text-mini text-amber-100">
        <AlertTriangle size={14} className="mt-0.5 flex-shrink-0 text-amber-300" aria-hidden="true" />
        <div className="min-w-0">
          <div className="font-semibold">Dedicated-account scheduled execution</div>
          <div className="text-amber-200/80">
            One deployment is the sole writer for one broker account. Multiple strategies and sleeves live inside that deployment.
          </div>
        </div>
      </div>
      {killSwitchBanner}
      {linkError && (
        <div role="alert" className="flex items-start gap-2 border-b border-red-500/30 bg-red-500/10 px-3 py-2 text-mini text-red-200">
          <span className="flex-1">Could not open the link: {linkError} Nothing else was selected in its place.</span>
          <button type="button" onClick={() => setLinkError(null)} className="text-red-300 hover:text-red-100 cursor-pointer">Dismiss</button>
        </div>
      )}
      {/* Main split */}
      <div className="flex-1 flex min-h-0">
        <div className="w-[220px] min-w-[220px] border-r border-slate-800">
          <DeploymentList />
        </div>
        <div className="flex-1 min-w-0">
          {selectedId ? (
            <DeploymentDetail key={selectedId} deploymentId={selectedId} pollIntervalMs={POLL_INTERVAL_MS} />
          ) : (
            <div className="h-full flex items-center justify-center text-tiny text-slate-500">
              Select a deployment
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
