// frontend/src/components/live/KillSwitchToggle.tsx
import { useState } from "react";
import { useLiveStore } from "@/stores/liveStore";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { errorText } from "./liveFormat";

export default function KillSwitchToggle() {
  const status = useLiveStore((s) => s.status);
  const toggleKillSwitch = useLiveStore((s) => s.toggleKillSwitch);
  const [confirming, setConfirming] = useState(false);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const active = status?.kill_switch_active ?? false;

  // Both directions are operator mutations: each one is confirmed first.
  const handleToggle = () => setConfirming(true);

  return (
    <>
      <button
        onClick={handleToggle}
        disabled={pending}
        className={`px-2 py-1 rounded text-mini font-semibold cursor-pointer ${
          active
            ? "bg-red-500/30 text-red-300 border border-red-500/50"
            : "bg-green-500/20 text-green-400 border border-green-500/40"
        }`}
      >
        {active ? "KILL SWITCH ON" : "Kill Switch Off"}
      </button>
      <ConfirmDialog
        open={confirming}
        title={active ? "Deactivate Kill Switch?" : "Activate Kill Switch?"}
        message={pending ? "Updating kill switch…" : error ? `Unable to update kill switch: ${error}` : active
          ? "Exposure-increasing submissions are allowed again. Deployments the kill switch disabled stay disabled until each is enabled."
          : "This loopback capability-protected action prevents non-dry-run order submissions until deactivated."}
        confirmLabel={pending ? "Updating…" : active ? "Deactivate" : "Activate"}
        danger={!active}
        confirmDisabled={pending}
        onConfirm={async () => {
          setPending(true);
          setError(null);
          try {
            await toggleKillSwitch(!active);
            setConfirming(false);
          } catch (e) {
            setError(errorText(e));
          } finally {
            setPending(false);
          }
        }}
        onCancel={() => { if (!pending) setConfirming(false); }}
      />
    </>
  );
}
