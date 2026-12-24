// Default data: the dataset an RTS script with no Import and no DataFile runs
// on. It is the shared `default_data` setting that the CLI, MCP and every run
// read (PHOTONTEST_DEFAULT_DATA, when set, wins over it).
import { useCallback, useEffect, useRef, useState } from "react";
import { getDefaultData, setDefaultData, SHOW_DEFAULT_DATA_EVENT, type DefaultDataState } from "@/api/settings";

const input = "w-full rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-mini text-slate-200 focus:border-indigo-500 focus:outline-none";

function describe(spec: DefaultDataState["default_data"]): string {
  if (!spec) return "";
  if (spec.kind === "yahoo" && Array.isArray(spec.symbols)) return `yahoo:${spec.symbols.join(",")}`;
  return spec.path ? String(spec.path) : JSON.stringify(spec);
}

function message(e: unknown): string {
  const text = e instanceof Error ? e.message : String(e);
  const detail = /"detail":\s*"([^"]+)"/.exec(text);
  return detail ? detail[1] : text;
}

export default function DefaultDataSection() {
  const [state, setState] = useState<DefaultDataState | null>(null);
  const [path, setPath] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [highlight, setHighlight] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const load = useCallback(() => {
    getDefaultData()
      .then((s) => { setState(s); setPath(describe(s.default_data)); })
      .catch((e) => setError(message(e)));
  }, []);
  useEffect(load, [load]);

  // A blocked Run asks for this picker: highlight it and focus the path.
  useEffect(() => {
    const show = () => {
      setHighlight(true);
      load();
      window.requestAnimationFrame(() => inputRef.current?.focus());
    };
    window.addEventListener(SHOW_DEFAULT_DATA_EVENT, show);
    return () => window.removeEventListener(SHOW_DEFAULT_DATA_EVENT, show);
  }, [load]);

  const save = async (value: string | null) => {
    setBusy(true);
    setError(null);
    try {
      const next = await setDefaultData(value);
      setState(next);
      setPath(describe(next.default_data));
      if (next.default_data) setHighlight(false);
    } catch (e) {
      setError(message(e));
    } finally {
      setBusy(false);
    }
  };

  const overridden = state?.effective && state.effective.origin && state.effective.origin !== "default_data setting";

  return (
    <div
      className={`space-y-1.5 rounded ${highlight ? "ring-2 ring-amber-400/80 p-1.5 -m-1.5" : ""}`}
      data-testid="default-data-section"
      data-highlight={highlight ? "true" : "false"}
    >
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Default data</h3>
      <p className="text-micro text-slate-500">
        RTS scripts with no Import and no DataFile run on this CSV or Parquet file (or folder of CSV files), or on
        yahoo:SPY,QQQ (free daily prices).
      </p>
      <input
        ref={inputRef}
        className={input}
        value={path}
        placeholder="/path/to/bars.parquet"
        aria-label="Default data path"
        onChange={(e) => setPath(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter") void save(path.trim() || null); }}
      />
      <div className="flex gap-1.5">
        <button
          type="button"
          disabled={busy || !path.trim()}
          onClick={() => void save(path.trim())}
          className="rounded bg-indigo-500 px-2 py-0.5 text-mini text-white hover:bg-indigo-400 cursor-pointer disabled:opacity-50 disabled:cursor-default"
        >
          Save
        </button>
        {state?.default_data && (
          <button
            type="button"
            disabled={busy}
            onClick={() => void save(null)}
            className="rounded border border-slate-700 px-2 py-0.5 text-mini text-slate-300 hover:border-slate-500 cursor-pointer"
          >
            Clear
          </button>
        )}
        <button
          type="button"
          onClick={() => window.dispatchEvent(new CustomEvent("photondesk:switch-sidebar", { detail: { mode: "data" } }))}
          className="text-mini text-indigo-400 hover:text-indigo-300 cursor-pointer"
          title="Pick a file on the Data page: Explorer, then Set as default data"
        >
          Pick from Data
        </button>
      </div>
      {!state?.default_data && !overridden && (
        <p className="text-micro text-amber-300" data-testid="default-data-unset">Not set: scripts without their own data cannot run.</p>
      )}
      {overridden && (
        <p className="text-micro text-slate-400">
          Runs now use {describe(state.effective)} from {state.effective?.origin}, which wins over this setting.
        </p>
      )}
      {(error ?? state?.error) && <p className="text-micro text-red-400">{error ?? state?.error}</p>}
    </div>
  );
}
