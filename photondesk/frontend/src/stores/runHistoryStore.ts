// Past versions of a portfolio: which script diff is open, and a request to show
// a run's script in its portfolio's editor. The request waits in the store so a
// portfolio tab that is still opening picks it up when it mounts.

import { create } from "zustand";
import { restoreRunVersion } from "@/api/runHistory";

export interface RunVersionRef {
  sessionId: string;
  runId: string;
}

interface RunHistoryState {
  /** The open script diff, from run `a` to run `b`. */
  diff: { a: string; b: string } | null;
  openDiff: (a: string, b: string) => void;
  closeDiff: () => void;
  /** A run whose script its portfolio's editor should show (read-only). */
  viewRequest: RunVersionRef | null;
  viewSource: (ref: RunVersionRef, sessionName?: string) => void;
  takeViewRequest: (sessionId: string) => RunVersionRef | null;
}

export const useRunHistoryStore = create<RunHistoryState>()((set, get) => ({
  diff: null,
  openDiff: (a, b) => set({ diff: { a, b } }),
  closeDiff: () => set({ diff: null }),
  viewRequest: null,
  viewSource: (ref, sessionName) => {
    set({ viewRequest: ref });
    // The portfolio's tab takes the request at once when it is open (only the
    // tab on screen is mounted). Otherwise open it; it takes the request on mount.
    // Re-opening an open tab would rebuild the layout and reset its views.
    window.setTimeout(() => {
      if (get().viewRequest !== ref) return;
      window.dispatchEvent(
        new CustomEvent("photondesk:open-session", {
          detail: { sessionId: ref.sessionId, name: sessionName ?? "Untitled Session" },
        }),
      );
    }, 50);
  },
  takeViewRequest: (sessionId) => {
    const request = get().viewRequest;
    if (!request || request.sessionId !== sessionId) return null;
    set({ viewRequest: null });
    return request;
  },
}));

/**
 * Make a past run's script and config the portfolio's current version. An open
 * portfolio tab reloads on the `photondesk:session-restored` event.
 */
export async function restoreVersion(ref: RunVersionRef): Promise<void> {
  await restoreRunVersion(ref.runId);
  window.dispatchEvent(new CustomEvent("photondesk:session-restored", { detail: ref }));
}
