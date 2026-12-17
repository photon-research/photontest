// An RTS session's .rts file on disk: save state, Ctrl+S save, outside edits.
//
// "Saved" means the editor text equals the file as last read or written. The
// file is looked at every few seconds (and when the window gets focus); when it
// differs from what this session read, the state is "changed" until the user
// keeps their version or loads the file's.

import { useCallback, useEffect, useRef, useState } from "react";
import { useRtsScriptStore } from "@/stores/rtsScriptStore";
import type { Session } from "@/types/session";

export type RtsSaveState = "saved" | "unsaved" | "saving" | "failed" | "changed";

export const FILE_POLL_MS = 5000;

interface Options {
  sessionId: string;
  /** False for a session without a file (nothing to save to). */
  enabled: boolean;
  /** The editor text now. */
  text: string;
  /** The file (sha256) the session was opened on, if it has a record of it. */
  initialSha?: string | null;
  /** The file's text replaced the editor text (Load theirs). */
  onLoaded: (session: Session) => void;
}

export function useRtsFile({ sessionId, enabled, text, initialSha = null, onLoaded }: Options) {
  const [baseline, setBaseline] = useState<string | null>(null);
  const [fileState, setFileState] = useState<"same" | "changed" | "missing" | null>(null);
  const [diskText, setDiskText] = useState<string | null>(null);
  const [encoding, setEncoding] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [needsUtf8, setNeedsUtf8] = useState<string[] | null>(null);
  // A status answer that started before a save or reload finished is stale.
  const seqRef = useRef(0);
  // The file this window last loaded, saved or reloaded: a save from another
  // window in between is a change on disk here, never a silent overwrite.
  const baseShaRef = useRef<string | null>(initialSha);
  useEffect(() => {
    if (baseShaRef.current === null) baseShaRef.current = initialSha;
  }, [initialSha]);
  const textRef = useRef(text);
  textRef.current = text;
  const onLoadedRef = useRef(onLoaded);
  onLoadedRef.current = onLoaded;

  const refresh = useCallback(async () => {
    const seq = seqRef.current;
    try {
      const status = await useRtsScriptStore.getState().fileStatus(sessionId, baseShaRef.current);
      if (seq !== seqRef.current) return;
      setFileState(status.state);
      setEncoding(status.encoding);
      setDiskText(status.disk_text);
      if (status.state === "same") {
        setBaseline(status.disk_text);
        // A session with no record of its file adopts the file it matches.
        if (baseShaRef.current === null) baseShaRef.current = status.sha256 ?? null;
      }
    } catch {
      // The status is advisory; a failed look keeps the last known state.
    }
  }, [sessionId]);

  useEffect(() => {
    if (!enabled) return;
    void refresh();
    const timer = setInterval(() => {
      if (document.visibilityState === "visible") void refresh();
    }, FILE_POLL_MS);
    const onFocus = () => { void refresh(); };
    window.addEventListener("focus", onFocus);
    return () => {
      clearInterval(timer);
      window.removeEventListener("focus", onFocus);
    };
  }, [enabled, refresh]);

  /** Write the editor text to the file. Resolves true when it was written. */
  const save = useCallback(async (options: { force?: boolean; convertToUtf8?: boolean } = {}) => {
    if (!enabled) return false;
    const sent = textRef.current;
    seqRef.current += 1;
    setSaving(true);
    setSaveError(null);
    try {
      const result = await useRtsScriptStore.getState().saveFile(sessionId, sent, { ...options, baseSha: baseShaRef.current });
      seqRef.current += 1;
      if (result.status === "saved") {
        baseShaRef.current = result.session.origin_file?.sha256 ?? null;
        setBaseline(sent);
        setDiskText(sent);
        setFileState("same");
        setEncoding(result.session.origin_file?.encoding ?? null);
        setNeedsUtf8(null);
        return true;
      }
      if (result.status === "changed_on_disk") {
        setFileState(result.disk_text === null ? "missing" : "changed");
        setDiskText(result.disk_text);
      } else {
        setNeedsUtf8(result.chars);
      }
      return false;
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : String(error));
      return false;
    } finally {
      setSaving(false);
    }
  }, [enabled, sessionId]);

  const loadTheirs = useCallback(async () => {
    seqRef.current += 1;
    try {
      const session = await useRtsScriptStore.getState().reloadFile(sessionId);
      seqRef.current += 1;
      const loaded = session.source_text ?? "";
      baseShaRef.current = session.origin_file?.sha256 ?? null;
      setBaseline(loaded);
      setDiskText(loaded);
      setFileState("same");
      setEncoding(session.origin_file?.encoding ?? null);
      onLoadedRef.current(session);
    } catch (error) {
      setSaveError(error instanceof Error ? error.message : String(error));
    }
  }, [sessionId]);

  const compare = useCallback(
    () => useRtsScriptStore.getState().compareFile(sessionId, textRef.current),
    [sessionId],
  );

  let saveState: RtsSaveState;
  if (saving) saveState = "saving";
  else if (fileState === "changed" || fileState === "missing") saveState = "changed";
  else if (saveError) saveState = "failed";
  else if (baseline !== null && text !== baseline) saveState = "unsaved";
  else saveState = "saved";

  return {
    saveState,
    fileState,
    diskText,
    encoding,
    saveError,
    needsUtf8,
    save,
    keepMine: () => save({ force: true }),
    convertToUtf8: () => save({ convertToUtf8: true }),
    cancelUtf8: () => setNeedsUtf8(null),
    loadTheirs,
    compare,
  };
}
