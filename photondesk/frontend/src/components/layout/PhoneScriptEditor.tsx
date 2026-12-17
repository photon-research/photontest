// The phone Script view of an RTS script: edit, see the live check under the
// text, and save to the .rts file (or to the portfolio when it has no file).
// A file changed elsewhere shows the same Keep mine / Load theirs bar as the desk.
// Test runs the text as it is in the editor (as the desk's Test does) and opens Results.

import { useRef, useState } from "react";
import { updateSessionSource } from "@/api/sessions";
import RtsSourceEditor from "@/components/session/RtsSourceEditor";
import RtsDiskBar from "@/components/session/RtsDiskBar";
import { SAVE_STATE } from "@/components/session/RtsToolbar";
import { useRtsFile, type RtsSaveState } from "@/components/session/useRtsFile";
import type { Session } from "@/types/session";

interface Props {
  session: Session;
  /** Run the editor text as an RTS Test. */
  onTest?: (text: string) => void;
  /** A Test is running: no second one. */
  testing?: boolean;
}

export default function PhoneScriptEditor({ session, onTest, testing = false }: Props) {
  const [text, setText] = useState(session.source_text ?? "");
  const textRef = useRef(text);
  textRef.current = text;
  const hasFile = !!session.origin_path;
  // A script with no file saves to the portfolio itself.
  const [savedText, setSavedText] = useState(text);
  const [plainState, setPlainState] = useState<"saving" | "failed" | null>(null);
  const file = useRtsFile({
    sessionId: session.id,
    enabled: hasFile,
    text,
    initialSha: session.origin_file?.sha256 ?? null,
    onLoaded: (loaded) => setText(loaded.source_text ?? ""),
  });

  let state: RtsSaveState;
  if (hasFile) state = file.saveState;
  else state = plainState ?? (text === savedText ? "saved" : "unsaved");

  const save = async () => {
    if (hasFile) {
      await file.save();
      return;
    }
    const sent = textRef.current;
    setPlainState("saving");
    try {
      await updateSessionSource(session.id, { source_text: sent, source_format: "rts" });
      setSavedText(sent);
      setPlainState(null);
    } catch {
      setPlainState("failed");
    }
  };

  const shown = SAVE_STATE[state];
  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-2 border-b border-slate-800 px-4 py-1.5">
        <p className="min-w-0 flex-1 truncate text-mini text-slate-400" title={session.origin_path ?? undefined}>
          {session.origin_path ?? session.name ?? "Script"}
        </p>
        <span className={`rounded px-1.5 py-0.5 text-mini font-medium ${shown.style}`} title={file.saveError ?? shown.title} data-testid="phone-save-state">
          {shown.label}
        </span>
        <button
          type="button"
          onClick={() => void save()}
          disabled={state === "saving" || state === "saved"}
          className="min-h-[40px] rounded bg-accent px-4 text-tiny font-medium text-white cursor-pointer disabled:opacity-40 disabled:cursor-default"
        >
          Save
        </button>
        {onTest && (
          <button
            type="button"
            onClick={() => onTest(textRef.current)}
            disabled={testing}
            data-testid="phone-test"
            className="min-h-[40px] rounded bg-green-700 px-4 text-tiny font-medium text-white cursor-pointer disabled:opacity-40 disabled:cursor-default"
          >
            {testing ? "Testing…" : "Test"}
          </button>
        )}
      </div>
      {hasFile && (file.fileState === "changed" || file.fileState === "missing") && (
        <RtsDiskBar
          missing={file.fileState === "missing"}
          onKeepMine={() => { void file.keepMine(); }}
          onLoadTheirs={() => { void file.loadTheirs(); }}
          onCompare={file.compare}
        />
      )}
      {(file.saveError || plainState === "failed") && (
        <div role="alert" className="border-b border-red-900 bg-red-950/40 px-4 py-1.5 text-mini text-red-200" data-testid="phone-save-error">
          Could not save{file.saveError ? `: ${file.saveError}` : "."}
        </div>
      )}
      {file.needsUtf8 && (
        <div role="alert" className="flex flex-wrap items-center gap-2 border-b border-amber-800 bg-amber-900/30 px-4 py-1.5 text-mini text-amber-200">
          <span className="flex-1">The file is Windows-1252 and cannot store {file.needsUtf8.join(" ")}.</span>
          <button type="button" onClick={() => { void file.convertToUtf8(); }} className="min-h-[40px] rounded border border-amber-600/70 px-3 cursor-pointer">Save as UTF-8</button>
          <button type="button" onClick={file.cancelUtf8} className="min-h-[40px] rounded border border-slate-700 px-3 text-slate-300 cursor-pointer">Cancel</button>
        </div>
      )}
      <div className="min-h-0 flex-1" data-testid="phone-script">
        <RtsSourceEditor
          key={session.id}
          sessionId={session.id}
          value={text}
          onChange={setText}
          originPath={session.origin_path ?? null}
          onSave={() => { void save(); }}
          onRun={onTest ? () => { if (!testing) onTest(textRef.current); } : undefined}
        />
      </div>
    </div>
  );
}
