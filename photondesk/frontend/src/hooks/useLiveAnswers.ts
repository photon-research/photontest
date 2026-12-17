// Whether a live daemon answers, so the shell shows its Live button only then.
// Asked once when the app opens and again when the window gets focus (a daemon
// started later shows up without a reload). Only the shell's button uses this;
// the Live views keep their own status reads.

import { useEffect, useState } from "react";
import { getDaemonStatus, listDaemons } from "@/api/live";
import { checkHealth } from "@/api/client";

async function anyDaemonAnswers(): Promise<boolean> {
  // Without the launcher capability the backend mounts no live routes; asking
  // would log a 404 in the browser console on every focus.
  const health = await checkHealth().catch(() => null);
  if (health?.live_routes === false) return false;
  const daemons = await listDaemons();
  const statuses = await Promise.all(
    daemons.map((daemon) => getDaemonStatus(daemon.name).catch(() => null)),
  );
  return statuses.some((status) => status?.available === true);
}

export function useLiveAnswers(enabled: boolean): boolean {
  const [answers, setAnswers] = useState(false);
  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    const check = () => {
      anyDaemonAnswers()
        .then((ok) => { if (!cancelled) setAnswers(ok); })
        .catch(() => { if (!cancelled) setAnswers(false); });
    };
    check();
    window.addEventListener("focus", check);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", check);
    };
  }, [enabled]);
  return enabled && answers;
}
