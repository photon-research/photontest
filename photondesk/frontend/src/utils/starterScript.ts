// First run: the starter RTS script (written by the backend with a small
// synthetic dataset in the default scripts folder) opened as a session.
import { starterScript } from "@/api/library";
import { useSessionStore } from "@/stores/sessionStore";
import type { Session } from "@/types/session";

export async function createStarterScriptSession(workspaceId: number): Promise<Session> {
  const loaded = await starterScript();
  return useSessionStore.getState().createSession({
    name: loaded.metadata.title,
    workspace_id: workspaceId,
    source_text: loaded.source_text,
    source_format: "rts",
    source_origin: "source",
    origin_path: loaded.origin_path,
    origin_file: loaded.origin_file,
    tags: ["rts"],
  });
}
