// First run: the starter RTS script (written by the backend with a small
// synthetic dataset in the default scripts folder) opened as a session. While it
// is still the shipped example, its tab runs it once when it opens, so a new
// install shows results, not just a script.
import { starterScript } from "@/api/library";
import { useSessionStore } from "@/stores/sessionStore";
import type { Session } from "@/types/session";

const runOnOpen = new Set<string>();

/** True once for a session that should run as soon as its tab opens (the first-run starter). */
export function takeRunOnOpen(sessionId: string): boolean {
  return runOnOpen.delete(sessionId);
}

export async function createStarterScriptSession(workspaceId: number): Promise<Session> {
  const loaded = await starterScript();
  const session = await useSessionStore.getState().createSession({
    name: loaded.metadata.title,
    workspace_id: workspaceId,
    source_text: loaded.source_text,
    source_format: "rts",
    source_origin: "source",
    origin_path: loaded.origin_path,
    origin_file: loaded.origin_file,
    tags: ["rts"],
  });
  if (loaded.run_on_open) runOnOpen.add(session.id);
  return session;
}
