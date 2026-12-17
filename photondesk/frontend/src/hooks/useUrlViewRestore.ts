// G5: opening a link (?session=…&run=…&tab=…&baseline=…) opens that portfolio
// on that run. The store already holds the run, tab and baseline from the
// address bar; this opens the portfolio's tab once the layout and the
// workspace's portfolios have settled (as the live digest link does), first
// switching to the portfolio's workspace when it lives in another one.

import { useEffect, useRef } from "react";
import { getSession } from "@/api/sessions";
import { useResultsViewStore } from "@/stores/resultsViewStore";
import type { Session } from "@/types/session";
import { UNTITLED_SCRIPT } from "@/constants/words";

interface Options {
  /** Layout, workspaces and the active workspace's portfolios are loaded. */
  ready: boolean;
  activeWorkspace: number;
  switchWorkspace: (index: number) => void;
}

export function useUrlViewRestore({ ready, activeWorkspace, switchWorkspace }: Options): void {
  const sessionRef = useRef<Session | null | undefined>(undefined);
  const doneRef = useRef(false);

  useEffect(() => {
    if (doneRef.current || !ready) return;
    const pending = useResultsViewStore.getState().pending;
    if (!pending) {
      doneRef.current = true;
      return;
    }
    let cancelled = false;
    const open = (session: Session) => {
      if (session.workspace_id !== activeWorkspace) {
        switchWorkspace(session.workspace_id);
        return; // runs again when the other workspace is ready
      }
      doneRef.current = true;
      window.requestAnimationFrame(() => {
        window.dispatchEvent(
          new CustomEvent("photondesk:open-session", {
            detail: { sessionId: session.id, name: session.name ?? UNTITLED_SCRIPT, runId: pending.runId },
          }),
        );
      });
    };
    if (sessionRef.current) {
      open(sessionRef.current);
      return;
    }
    getSession(pending.sessionId)
      .then((session) => {
        sessionRef.current = session;
        if (!cancelled) open(session);
      })
      .catch(() => {
        doneRef.current = true; // the linked portfolio is gone: start as usual
      });
    return () => { cancelled = true; };
  }, [ready, activeWorkspace, switchWorkspace]);
}
