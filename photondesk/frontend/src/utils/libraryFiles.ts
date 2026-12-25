// Strategy files in the user's library folders: list them, and open one as a session.
import { browseRoot, listRoots, loadFile, sessionForFile } from "@/api/library";
import { SHOW_SESSION_EVENT } from "@/stores/agentFollowStore";
import { useSessionStore } from "@/stores/sessionStore";
import { useWorkspaceStore } from "@/stores/workspaceStore";
import type { LibraryEntry, LibraryRoot } from "@/types/library";

/** One file below a library folder; `fullPath` is the path its session keeps. */
export interface LibraryFile {
  root: LibraryRoot;
  path: string;
  fullPath: string;
}

/** The server's own words for a failed request ({"detail": "..."}), else the error text. */
export function errorText(err: unknown): string {
  const text = err instanceof Error ? err.message : String(err);
  const detail = /"detail":\s*("(?:[^"\\]|\\.)+")/.exec(text)?.[1];
  return detail ? (JSON.parse(detail) as string) : text;
}

/** Every strategy file below one library folder. */
export async function filesIn(root: LibraryRoot): Promise<LibraryFile[]> {
  const separator = root.path.includes("\\") ? "\\" : "/";
  const files = (entry: LibraryEntry): LibraryFile[] => entry.type === "dir"
    ? (entry.children ?? []).flatMap(files)
    : [{ root, path: entry.path, fullPath: `${root.path}${separator}${entry.path}` }];
  return files(await browseRoot(root.id));
}

/** Every strategy file in the user's own library folders, the scripts folder first. */
export async function listOwnFiles(): Promise<LibraryFile[]> {
  const roots = (await listRoots()).filter((r) => !r.builtin && r.accessible);
  return (await Promise.all(roots.map(filesIn))).flat();
}

/** The script file a text names by its whole path (also in the quotes of a copied one), else null. */
export function wholePath(text: string): string | null {
  const path = text.trim().replace(/^(["'])(.*)\1$/, "$2");
  return /^(~?[\\/]|[A-Za-z]:[\\/]).*\.(rts|pts|py)$/i.test(path) ? path : null;
}

/** Open a library file (without `root`: a file by its whole path) as a session. An .rts file opened before reopens its
 *  session (with its run history). */
export async function openLibraryFile(
  root: LibraryRoot | null, path: string, onOpenSession: (sessionId: string, name: string) => void,
): Promise<void> {
  const result = await loadFile(root?.id ?? null, path);
  const store = useSessionStore.getState();
  const workspaceId = useWorkspaceStore.getState().activeIndex;
  const tags = root ? ["from-library", root.label] : [];
  if (result.source_format === "rts") {
    // One script, one session: a file opened before reopens its session
    // (with its run history), in the workspace it lives in.
    const existing = result.origin_path ? await sessionForFile(result.origin_path) : null;
    if (existing) {
      if (existing.workspace_id === workspaceId) {
        if (!store.sessions.some((s) => s.id === existing.id)) await store.fetchSessions({ workspace_id: workspaceId });
        onOpenSession(existing.id, existing.name ?? "Untitled");
      } else {
        window.dispatchEvent(new CustomEvent(SHOW_SESSION_EVENT, {
          detail: {
            session_id: existing.id, name: existing.name, workspace_id: existing.workspace_id,
            run_id: null, line: null, col: null, tab: null,
          },
        }));
      }
      return;
    }
    // Authored RTS opens as written; it runs through Test/Optimize/Scan.
    const session = await store.createSession({
      name: result.metadata.title,
      workspace_id: workspaceId,
      source_text: result.source_text,
      source_format: "rts",
      source_origin: "source",
      origin_path: result.origin_path,
      origin_file: result.origin_file,
      tags,
    });
    onOpenSession(session.id, session.name ?? "Untitled");
    return;
  }
  const session = await store.createSession({
    name: result.metadata.title,
    portfolio_config: result.portfolio_config,
    source_text: result.source_text,
    workspace_id: workspaceId,
    source_format: "pts",
    source_sync_status: result.portfolio_config ? "synced" : "invalid",
    // X1: PTS-imported sessions are source-defined — preserve the Source editor.
    source_origin: "source",
    data_source: (result.portfolio_config as Record<string, unknown>)?.data_source as string ?? "",
    start_date: (result.portfolio_config as Record<string, unknown>)?.start_date as string ?? "2020-01-01",
    end_date: (result.portfolio_config as Record<string, unknown>)?.end_date as string ?? "2024-01-01",
    engine_options: (result.portfolio_config as Record<string, unknown>)?.engine_options as Record<string, unknown> ?? {},
    tags,
    notes: result.metadata.description,
  });
  onOpenSession(session.id, session.name ?? "Untitled");
}
