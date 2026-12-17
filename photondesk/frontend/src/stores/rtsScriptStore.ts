// Authored RTS scripts: the language reference (fetched once), the live check,
// and the script's .rts file on disk (save, status, reload, compare, new file).

import { create } from "zustand";
import * as realtestApi from "@/api/realtest";
import * as sessionsApi from "@/api/sessions";
import * as libraryApi from "@/api/library";
import { useSessionStore } from "./sessionStore";
import type { RtsCheckResult, RtsFileSaveResult, RtsFileStatus, RtsLineDiff, RtsReference } from "@/types/rts";
import type { Session } from "@/types/session";
import type { LibraryRoot } from "@/types/library";

interface RtsScriptState {
  reference: RtsReference | null;
  loadReference: () => Promise<void>;
  check: (text: string, path: string | null, signal?: AbortSignal) => Promise<RtsCheckResult>;
  saveFile: (
    sessionId: string,
    text: string,
    options?: { force?: boolean; convertToUtf8?: boolean; baseSha?: string | null },
  ) => Promise<RtsFileSaveResult>;
  fileStatus: (sessionId: string, baseSha?: string | null) => Promise<RtsFileStatus>;
  reloadFile: (sessionId: string) => Promise<Session>;
  compareFile: (sessionId: string, text: string) => Promise<RtsLineDiff>;
  libraryRoots: () => Promise<LibraryRoot[]>;
  addLibraryRoot: (path: string) => Promise<LibraryRoot>;
  /** The default scripts folder (root null until first used). */
  defaultRoot: () => Promise<libraryApi.DefaultScriptsRoot>;
  /** Create the default scripts folder and add it to the library. */
  createDefaultRoot: () => Promise<LibraryRoot>;
  /** Write a new .rts file in a library folder and open it as a session. */
  createScriptSession: (rootId: string, path: string, text: string, workspaceId: number) => Promise<Session>;
}

let referenceRequest: Promise<void> | null = null;

/** Every list present, even when the backend could not find the language guide. */
export function completeReference(ref: Partial<RtsReference> | null | undefined): RtsReference {
  const items: Partial<RtsReference["items"]> = ref?.items ?? {};
  return {
    sections: ref?.sections ?? [],
    items: {
      settings: items.settings ?? [],
      import: items.import ?? [],
      strategy: items.strategy ?? [],
      group: items.group ?? [],
    },
    functions: ref?.functions ?? [],
    fields: ref?.fields ?? [],
  };
}

export const useRtsScriptStore = create<RtsScriptState>((set) => ({
  reference: null,

  loadReference: () => {
    if (!referenceRequest) {
      referenceRequest = realtestApi
        .getRtsLanguage()
        .then((reference) => set({ reference: completeReference(reference) }))
        .catch(() => {
          referenceRequest = null; // try again next time an editor opens
        });
    }
    return referenceRequest;
  },

  check: (text, path, signal) => realtestApi.checkRtsScript(text, path, signal),
  saveFile: (sessionId, text, options) => sessionsApi.saveSessionFile(sessionId, text, options),
  fileStatus: (sessionId, baseSha) => sessionsApi.getSessionFile(sessionId, baseSha),
  reloadFile: (sessionId) => sessionsApi.reloadSessionFile(sessionId),
  compareFile: (sessionId, text) => sessionsApi.compareSessionFile(sessionId, text),

  libraryRoots: () => libraryApi.listRoots(),
  addLibraryRoot: (path) => libraryApi.addRoot(path, path.split(/[\\/]/).filter(Boolean).pop() ?? path),
  defaultRoot: () => libraryApi.getDefaultRoot(),
  createDefaultRoot: async () => {
    const { root } = await libraryApi.createDefaultRoot();
    if (!root) throw new Error("Could not create the scripts folder");
    return root;
  },

  createScriptSession: async (rootId, path, text, workspaceId) => {
    const loaded = await libraryApi.createScript(rootId, path, text);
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
  },
}));

/** Test hook: forget the cached reference request. */
export function resetRtsReferenceForTests() {
  referenceRequest = null;
  useRtsScriptStore.setState({ reference: null });
}
