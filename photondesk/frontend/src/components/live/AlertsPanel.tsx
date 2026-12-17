// frontend/src/components/live/AlertsPanel.tsx
import { useEffect, useState } from "react";
import * as api from "@/api/live";
import type { LiveAlert } from "@/types/live";
import { errorText } from "./liveFormat";

interface Props {
  deploymentId?: string;
  pollIntervalMs?: number;
}

export default function AlertsPanel({ deploymentId, pollIntervalMs = 30_000 }: Props) {
  const [alerts, setAlerts] = useState<LiveAlert[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [dismissError, setDismissError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const loadAlerts = () => api.listAlerts(deploymentId)
      .then((data) => {
        if (!active) return;
        setAlerts(data);
        setError(null);
      })
      .catch((err: unknown) => {
        if (active) setError(errorText(err));
      });
    void loadAlerts();
    const timer = window.setInterval(loadAlerts, pollIntervalMs);
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [deploymentId, pollIntervalMs]);

  const handleAcknowledge = async (alertId: string) => {
    setDismissError(null);
    try {
      await api.acknowledgeAlert(alertId);
      setAlerts((prev) => prev.filter((a) => a.alert_id !== alertId));
    } catch (e) {
      setDismissError(errorText(e));
    }
  };

  if (error) {
    return <div className="text-mini text-red-400 py-2">Error loading alerts: {error}</div>;
  }

  if (alerts.length === 0) {
    return <div className="text-mini text-slate-500 py-2">No alerts</div>;
  }

  return (
    <div className="space-y-1">
      {dismissError && <div role="alert" className="text-mini text-red-400">Could not dismiss alert: {dismissError}</div>}
      {alerts.map((a) => (
        <div key={a.alert_id} className="flex items-start gap-2 bg-slate-800/50 rounded p-2">
          <div className="flex-1 min-w-0">
            <div className="text-mini font-semibold text-amber-400">{a.alert_type}</div>
            <div className="text-mini text-slate-400">{a.message}</div>
          </div>
          <button
            onClick={() => handleAcknowledge(a.alert_id)}
            className="text-micro text-slate-500 hover:text-slate-300 cursor-pointer flex-shrink-0"
          >
            Dismiss
          </button>
        </div>
      ))}
    </div>
  );
}
