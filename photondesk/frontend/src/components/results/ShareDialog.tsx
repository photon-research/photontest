import { useEffect, useId, useState } from "react";
import { deleteShare, previewShare, uploadShare, type ShareMade, type SharePreview } from "@/api/share";

interface Props {
  sessionId: string;
  runId: string;
  /** Only an .rts script can be shared for others to run. */
  canShareScript: boolean;
  onClose: () => void;
}

function message(error: unknown): string {
  const text = error instanceof Error ? error.message : String(error);
  return text || "Something went wrong.";
}

/** Share a run by link: shows exactly what goes out, uploads only after the person presses Upload. */
export default function ShareDialog({ sessionId, runId, canShareScript, onClose }: Props) {
  const titleId = useId();
  const [withScript, setWithScript] = useState(false);
  const [hideSymbols, setHideSymbols] = useState(false);
  const [isPublic, setIsPublic] = useState(false);
  const [dark, setDark] = useState(false);
  const [title, setTitle] = useState("");
  const [preview, setPreview] = useState<SharePreview | null>(null);
  const [showData, setShowData] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [made, setMade] = useState<ShareMade | null>(null);
  const [deleted, setDeleted] = useState(false);
  const [copied, setCopied] = useState<"link" | "badge" | null>(null);
  const options = { with_script: withScript, hide_symbols: hideSymbols, public: isPublic, title: title.trim() || null,
    theme: dark ? "dark" : "paper" } as const;

  useEffect(() => {
    if (made) return undefined;
    let cancelled = false;
    setPreview(null);
    const timer = setTimeout(() => {
      previewShare(sessionId, runId, options)
        .then((shown) => { if (!cancelled) { setPreview(shown); setError(null); } })
        .catch((e) => { if (!cancelled) setError(message(e)); });
    }, 250);
    return () => { cancelled = true; clearTimeout(timer); };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- options is rebuilt from these each render
  }, [sessionId, runId, withScript, hideSymbols, isPublic, title, dark, made]);

  const upload = async () => {
    if (!preview || busy) return;
    setBusy(true);
    setError(null);
    try {
      setMade(await uploadShare(sessionId, runId, { ...options, digest: preview.digest }));
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  const remove = async () => {
    if (!made || busy) return;
    setBusy(true);
    try {
      await deleteShare(made.id);
      setDeleted(true);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  const copy = async (what: "link" | "badge") => {
    if (!made) return;
    try {
      await navigator.clipboard.writeText(what === "link" ? made.url : made.markdown);
      setCopied(what);
    } catch {
      setCopied(null);
    }
  };

  const toggle = (label: string, checked: boolean, onChange: (v: boolean) => void, disabled = false, hint = "") => (
    <label className={`flex items-center gap-2 text-mini ${disabled ? "text-slate-500" : "text-slate-300"}`} title={hint}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onClose}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        data-testid="share-dialog"
        className="bg-slate-800 border border-slate-700 rounded-lg p-4 w-[600px] max-w-[95vw] max-h-[90vh] overflow-y-auto shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id={titleId} className="text-cozy font-semibold text-slate-200 mb-1">Share this run by link</h3>
        {made ? (
          <div className="space-y-3">
            {deleted ? (
              <p className="text-mini text-slate-300">Deleted. The link no longer works.</p>
            ) : (
              <>
                <p className="text-mini text-slate-400">
                  Anyone with the link can see it; {made.public ? "search engines may list it." : "we ask search engines to leave it out."}
                </p>
                <div className="flex gap-2">
                  <input readOnly value={made.url} aria-label="Share link"
                    className="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-mini text-slate-200" />
                  <button type="button" onClick={() => void copy("link")} className="px-3 py-1 text-tiny text-white rounded bg-indigo-500 hover:bg-indigo-400 cursor-pointer">
                    {copied === "link" ? "Copied" : "Copy"}
                  </button>
                  <a href={made.url} target="_blank" rel="noopener noreferrer" className="px-3 py-1 text-tiny text-slate-200 rounded border border-slate-600 hover:border-slate-400">
                    Open
                  </a>
                </div>
                <p className="text-mini text-slate-300">Badge for a README or a post</p>
                <div className="flex gap-2">
                  <input readOnly value={made.markdown} aria-label="Badge Markdown"
                    className="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1 text-tiny font-mono text-slate-300" />
                  <button type="button" onClick={() => void copy("badge")} className="px-3 py-1 text-tiny text-slate-200 rounded border border-slate-600 hover:border-slate-400 cursor-pointer">
                    {copied === "badge" ? "Copied" : "Copy"}
                  </button>
                </div>
                <p className="text-tiny text-slate-500">
                  Saved on this computer. Delete it here or with <code>photontest share delete {made.id}</code>.
                </p>
              </>
            )}
            {error && <p className="text-mini text-red-400" role="alert">{error}</p>}
            <div className="flex gap-2 justify-end">
              {!deleted && (
                <button type="button" onClick={() => void remove()} disabled={busy} className="px-3 py-1 text-tiny text-red-300 hover:text-red-200 cursor-pointer disabled:opacity-50">
                  Delete link
                </button>
              )}
              <button type="button" onClick={onClose} className="px-3 py-1 text-tiny text-slate-200 rounded border border-slate-600 cursor-pointer">Close</button>
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <p className="text-mini text-slate-400">
              A page on photonresearch.dev with this run's chart, key numbers, settings and a trade summary, made with
              PhotonTest. Nothing leaves this computer until you press Upload.
            </p>
            <label className="block text-mini text-slate-300">
              Title
              <input value={title} onChange={(e) => setTitle(e.target.value)} maxLength={100}
                placeholder={preview?.payload.title ?? ""}
                className="mt-1 w-full bg-slate-900 border border-slate-700 rounded px-2 py-1 text-mini text-slate-200" />
            </label>
            <div className="space-y-1">
              {toggle("Include the script, so others can run it", withScript, setWithScript, !canShareScript || hideSymbols,
                canShareScript ? "The script names its symbols, so it cannot go with hidden symbols" : "Only an .rts script can be shared")}
              {toggle("Hide symbol names", hideSymbols, setHideSymbols, withScript)}
              {toggle("Let search engines list it", isPublic, setIsPublic)}
              {toggle("Dark page (default: the photonresearch.dev paper look)", dark, setDark)}
            </div>
            <div>
              <p className="text-mini text-slate-300 mb-1">What goes out</p>
              <pre data-testid="share-preview" className="bg-slate-900 border border-slate-700 rounded p-2 text-tiny text-slate-300 whitespace-pre-wrap">
                {preview ? preview.preview : error ? "" : "Preparing..."}
              </pre>
              {preview && (
                <button type="button" onClick={() => setShowData(!showData)} className="text-tiny text-slate-400 hover:text-slate-200 cursor-pointer mt-1">
                  {showData ? "Hide the exact data" : "Show the exact data"}
                </button>
              )}
              {preview && !preview.card && (
                <p className="text-tiny text-slate-500 mt-1">
                  No link picture: chat apps show the PhotonTest card. Install the share extra (Pillow) for this run's own chart.
                </p>
              )}
              {preview?.card && (
                <figure className="mt-2">
                  <img src={preview.card} alt="The picture chat apps show for the link" className="w-full rounded border border-slate-700" />
                  <figcaption className="text-tiny text-slate-500 mt-1">The picture chat apps and X show for the link.</figcaption>
                </figure>
              )}
              {showData && preview && (
                <pre className="mt-1 max-h-60 overflow-auto bg-slate-900 border border-slate-700 rounded p-2 text-tiny text-slate-400">
                  {JSON.stringify(preview.payload, null, 2)}
                </pre>
              )}
            </div>
            {error && <p className="text-mini text-red-400" role="alert">{error}</p>}
            <p className="text-tiny text-slate-500">
              Not investment advice. You can delete the page any time. <a href="https://photonresearch.dev/r/terms" target="_blank" rel="noopener noreferrer" className="underline">Share terms</a>
            </p>
            <div className="flex gap-2 justify-end">
              <button type="button" onClick={onClose} className="px-3 py-1 text-tiny text-slate-400 hover:text-slate-200 cursor-pointer">Cancel</button>
              <button type="button" onClick={() => void upload()} disabled={!preview || busy}
                className="px-3 py-1 text-tiny text-white rounded bg-indigo-500 hover:bg-indigo-400 cursor-pointer disabled:opacity-50 disabled:cursor-default">
                {busy ? "Uploading..." : "Upload"}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
