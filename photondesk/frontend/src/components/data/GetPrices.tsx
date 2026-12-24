// Get prices: type symbols, download their free daily prices, and use them in a script.

import { useState } from "react";
import { getYahooPrices, type YahooPrices } from "@/api/data";
import { setDefaultData } from "@/api/settings";
import { NEW_RTS_EVENT, yahooImport, type NewRtsRequest } from "@/templates/rtsTemplate";
import { errorText } from "@/utils/libraryFiles";

const button = "px-2 py-0.5 text-mini rounded border border-slate-700 bg-slate-800 text-slate-300 hover:border-indigo-500 hover:text-indigo-300 cursor-pointer disabled:opacity-50";

export default function GetPrices() {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [prices, setPrices] = useState<YahooPrices | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const act = async (step: () => Promise<void>) => {
    setBusy(true);
    setNote(null);
    setError(null);
    try {
      await step();
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  const behind = Object.entries(prices?.behind ?? {}).map(([symbol, last]) => `${symbol} (last day ${last})`).join(", ");

  const get = () => act(async () => {
    setPrices(null);
    setPrices(await getYahooPrices(text.split(/[\s,;]+/).filter(Boolean)));
  });

  return (
    <section aria-label="Get prices" className="flex-shrink-0 border-b border-slate-800 px-4 py-3 text-mini text-slate-400">
      <form className="flex items-center gap-2" onSubmit={(e) => { e.preventDefault(); void get(); }}>
        <label htmlFor="get-prices-symbols" className="text-tiny font-semibold text-slate-300">Get prices</label>
        <input
          id="get-prices-symbols"
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="SPY, QQQ, IWM"
          className="w-64 rounded border border-slate-700 bg-slate-900 px-2 py-0.5 text-tiny text-slate-200 placeholder-slate-500 outline-none focus:border-indigo-500"
        />
        <button type="submit" disabled={busy || !text.trim()} className="rounded bg-indigo-500 px-3 py-0.5 text-tiny font-medium text-white hover:bg-indigo-400 cursor-pointer disabled:opacity-50 disabled:cursor-default">
          {busy ? "Working…" : "Get"}
        </button>
        <span className="text-slate-500">Free daily prices from Yahoo Finance, adjusted for splits and dividends.</span>
      </form>
      {error && <p role="alert" className="mt-2 text-red-400">{error}</p>}
      {prices && (
        <div className="mt-2 space-y-1.5">
          <p role="status" title={prices.folder}>
            Saved {prices.symbols.join(", ")}: {behind
              ? `from ${prices.start}, the newest to ${prices.end}. Behind: ${behind}`
              : `${prices.start} to ${prices.end}`}. Put these lines at the top of a script to use them:
          </p>
          <pre className="rounded border border-slate-800 bg-slate-900 px-2 py-1 font-mono text-slate-300">{yahooImport(prices.symbols)}</pre>
          <div className="flex items-center gap-1">
            <button type="button" disabled={busy} className={button} onClick={() => void act(async () => {
              await navigator.clipboard.writeText(yahooImport(prices.symbols));
              setNote("Copied.");
            })}>
              Copy lines
            </button>
            <button type="button" className={button} onClick={() => window.dispatchEvent(
              new CustomEvent<NewRtsRequest>(NEW_RTS_EVENT, { detail: { symbols: prices.symbols } }),
            )}>
              New script with these prices
            </button>
            <button type="button" disabled={busy} title="RTS scripts with no Import and no DataFile run on these prices" className={button} onClick={() => void act(async () => {
              await setDefaultData(`yahoo:${prices.symbols.join(",")}`);
              setNote("Scripts without their own data now use these prices.");
            })}>
              Set as default data
            </button>
            {note && <span role="status" className="text-positive">{note}</span>}
          </div>
        </div>
      )}
    </section>
  );
}
