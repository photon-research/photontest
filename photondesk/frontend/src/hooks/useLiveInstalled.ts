// Whether this copy has the live part (PhotonLive Pro). The shell then shows its Live button, also while the
// server does not answer: the Live view says so and has a Retry. "Paper trade this" asks the same.

import { useEffect, useState } from "react";
import { checkHealth } from "@/api/client";

/** The backend serves live routes. A backend that cannot say (it is still starting) throws. */
export async function liveInstalled(): Promise<boolean> {
  return (await checkHealth()).live_routes !== false;
}

/** Asked when the app opens, and again on focus in case the app's own backend was not up yet. */
export function useLiveInstalled(enabled: boolean): boolean {
  const [installed, setInstalled] = useState(false);
  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    const check = () => {
      liveInstalled().then((yes) => { if (!cancelled) setInstalled(yes); }).catch(() => {});
    };
    check();
    window.addEventListener("focus", check);
    return () => {
      cancelled = true;
      window.removeEventListener("focus", check);
    };
  }, [enabled]);
  return enabled && installed;
}
