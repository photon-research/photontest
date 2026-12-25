// The evening run by itself: the switch, where its messages go, and the page it made last.
import { useEffect, useState } from "react";
import { getEvening, setEvening, type EveningState } from "@/api/settings";
import { errorText } from "@/utils/libraryFiles";

const BUTTON = "rounded border border-slate-700 px-2 py-0.5 text-mini text-slate-300 hover:border-slate-500 cursor-pointer disabled:opacity-50 disabled:cursor-default";

export default function EveningSection() {
  const [state, setState] = useState<EveningState | null>(null);
  const [address, setAddress] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => { getEvening().then(setState, (e) => setError(errorText(e))); }, []);

  const put = async (on: boolean) => {
    setBusy(true);
    setError(null);
    try {
      setState(await setEvening(on, address.trim() || undefined));
      setAddress("");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="space-y-1.5" data-testid="evening-section">
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Evening run</h3>
      <p className="text-micro text-slate-500">
        Makes the order sheets for tomorrow and adds the new day to frozen scripts, from 45 minutes after the US market has closed, when the closes are final.
      </p>
      {state && !state.ready && <p className="text-micro text-slate-400">It has no script yet. Give it one: photontest evening dip.rts</p>}
      {state && (state.ready || state.on) && (
        <>
          {state.on && <p className="text-micro text-slate-300">On. It starts next {state.next}.{state.host && ` Messages go to ${state.host}.`}</p>}
          {state.unsent && <p className="text-micro text-amber-300">The last message did not go out. The next start sends it.</p>}
          <input
            type="password"
            autoComplete="off"
            className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-0.5 text-mini text-slate-200 focus:border-indigo-500 focus:outline-none"
            value={address}
            placeholder={state.host ? "Another address for messages" : "https://ntfy.sh/a-long-name-only-you-know"}
            aria-label="Address for messages"
            title="An ntfy topic or the webhook of a chat. It gets a message when there is something to do."
            onChange={(e) => setAddress(e.target.value)}
          />
          <div className="flex gap-1.5">
            {(!state.on || address.trim()) && (
              <button type="button" disabled={busy} className={BUTTON} onClick={() => void put(true)}>{state.on ? "Save the address" : "Start every evening"}</button>
            )}
            {state.on && <button type="button" disabled={busy} className={BUTTON} onClick={() => void put(false)}>Stop</button>}
          </div>
        </>
      )}
      {state?.page && (
        <p className="text-micro text-slate-400">
          The last page: {state.page.split("\n")[0]} · <button type="button" className="text-indigo-300 hover:underline cursor-pointer"
            onClick={() => window.dispatchEvent(new CustomEvent("photondesk:open-evening"))}>Open</button>
        </p>
      )}
      {error && <p role="alert" className="text-micro text-red-400">{error}</p>}
    </section>
  );
}
