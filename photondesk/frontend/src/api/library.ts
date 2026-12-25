import { apiGet, apiPost } from "./client";
import type { LibraryRoot, LibraryEntry, LibraryLoadResult } from "@/types/library";

export async function listRoots(): Promise<LibraryRoot[]> {
  return apiGet<LibraryRoot[]>("/library/roots");
}

export async function addRoot(path: string, label: string): Promise<LibraryRoot> {
  return apiPost<LibraryRoot>("/library/roots", { path, label });
}

export async function browseRoot(rootId: string): Promise<LibraryEntry> {
  return apiGet<LibraryEntry>(`/library/browse/${rootId}`);
}

/** A file of a library folder, or without one (null) the file of that whole path. */
export async function loadFile(rootId: string | null, path: string): Promise<LibraryLoadResult> {
  const params = new URLSearchParams(rootId === null ? { path } : { root_id: rootId, path });
  return apiGet<LibraryLoadResult>(`/library/load?${params}`);
}

/** Write a new .rts file in a library folder; returns it as loaded. */
export async function createScript(rootId: string, path: string, sourceText: string): Promise<LibraryLoadResult> {
  return apiPost<LibraryLoadResult>("/library/scripts", { root_id: rootId, path, source_text: sourceText });
}

/** The default scripts folder; `root` is null until it is first used. */
export interface DefaultScriptsRoot {
  path: string;
  root: LibraryRoot | null;
}

export async function getDefaultRoot(): Promise<DefaultScriptsRoot> {
  return apiGet<DefaultScriptsRoot>("/library/default-root");
}

/** Create the default scripts folder (if needed) and add it to the library. */
export async function createDefaultRoot(): Promise<DefaultScriptsRoot> {
  return apiPost<DefaultScriptsRoot>("/library/default-root", {});
}

/** The first-run script (with its small synthetic dataset), written when missing. */
export async function starterScript(): Promise<LibraryLoadResult> {
  return apiPost<LibraryLoadResult>("/library/starter", {});
}

/** The session already opened from this .rts file, or null. */
export async function sessionForFile(path: string): Promise<{ id: string; name: string | null; workspace_id: number } | null> {
  return apiGet(`/library/session?${new URLSearchParams({ path })}`);
}
