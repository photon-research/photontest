// Header button that pins a metric: it stays the first metric column and the
// chart panel shows it (bar metric and scatter Y).

import { Pin, PinOff } from "lucide-react";
import { useCompareStore } from "@/stores/compareStore";

export default function PinButton({ metricKey, label, pinned }: { metricKey: string; label: string; pinned: boolean }) {
  return (
    <button
      type="button"
      aria-label={pinned ? `Unpin ${label}` : `Pin ${label}`}
      aria-pressed={pinned}
      title={pinned ? "Unpin" : "Pin: keep this metric first and show it in the chart panel"}
      onClick={() => useCompareStore.getState().setPinnedMetric(pinned ? null : metricKey)}
      className={`rounded p-px cursor-pointer ${
        pinned ? "text-amber-300" : "text-slate-500 hover:text-slate-300"
      }`}
    >
      {pinned ? <PinOff size={10} aria-hidden="true" /> : <Pin size={10} aria-hidden="true" />}
    </button>
  );
}
