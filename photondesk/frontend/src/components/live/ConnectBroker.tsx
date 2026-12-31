// The first visit (paper keys, and who tells you when something is wrong), and later more accounts and other addresses. The same
// functions as `photontest-live setup`, on this computer; a key goes to this app's own backend and no further.

import { useState } from "react";
import { setupStep } from "@/api/live";
import type { AccountKind, SetupState } from "@/types/live";
import { FIELD, PLAIN, PRIMARY, RealMoney, errorText } from "./liveFormat";

const COMMAND = "mt-2 block select-all rounded-lg bg-slate-900 px-3 py-2 font-mono text-snug text-slate-200";

const LINK = "text-indigo-300 underline cursor-pointer";

const Out = ({ to, children }: { to: string; children: string }) =>
  <a href={to} target="_blank" rel="noopener noreferrer" className="text-indigo-300 underline">{children}</a>;

/** A topic nobody can guess: whoever knows it can read and send the messages. */
const topic = () => `https://ntfy.sh/photontest-${[...crypto.getRandomValues(new Uint8Array(6))].map((n) => n.toString(16).padStart(2, "0")).join("")}`;

function Field({ label, help, value, onChange, secret, children }: {
  label: string; help: string; value: string; onChange: (text: string) => void; secret?: boolean; children?: React.ReactNode;
}) {
  return (
    <div>
      <label className="block text-reg text-slate-200">{label}
        <input value={value} onChange={(e) => onChange(e.target.value)} type={secret ? "password" : "text"} autoComplete="off" spellCheck={false}
          className={`${FIELD} mt-1 block w-full`} />
      </label>
      <p className="mt-1 text-snug text-slate-400">{help} {children}</p>
    </div>
  );
}

type Step = Parameters<typeof setupStep>;

/** Runs steps of the set-up one after the other, and gives on what they said. */
function useSteps(onDone: (said: string) => void) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async (...steps: Step[]) => {
    setBusy(true);
    setError(null);
    try {
      const said: string[] = [];
      for (const step of steps) said.push((await setupStep(...step)).say);
      onDone(said.filter(Boolean).join("\n"));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(false);
    }
  };
  return { busy, run, failed: error && <p role="alert" className="whitespace-pre-line text-reg text-red-300">{error}</p> };
}

function Addresses({ setup, alert, watch, setAlert, setWatch, off }: {
  setup: SetupState; alert: string; watch: string; setAlert: (text: string) => void; setWatch: (text: string) => void;
  /** A button that ends the messages to a saved address. */
  off?: (what: "alert" | "watch") => React.ReactNode;
}) {
  const now = (host: string) => host ? `Now: ${host}. ` : "";
  return (
    <>
      <Field label="Your phone (optional)" value={alert} onChange={setAlert}
        help={`${now(setup.phone)}It rings when something did not happen. Install the free ntfy app and subscribe there to this address.`}>
        <button type="button" className={LINK} onClick={() => setAlert(topic())}>Make me an address</button>
        {setup.phone && off?.("alert")}
      </Field>
      <Field label="Watch address (optional)" value={watch} onChange={setWatch}
        help={`${now(setup.watch)}Tells you when this computer is off. Make a free check at healthchecks.io and paste its address.`}>
        <Out to="https://healthchecks.io">Open healthchecks.io</Out>
        {setup.watch && off?.("watch")}
      </Field>
    </>
  );
}

const addressSteps = (alert: string, watch: string): Step[] => [
  ...(alert.trim() ? [["alert", { address: alert }] as Step] : []), ...(watch.trim() ? [["watch", { address: watch }] as Step] : [])];

export default function ConnectBroker({ setup, onDone }: { setup: SetupState; onDone: (said: string) => void }) {
  const [key, setKey] = useState("");
  const [secret, setSecret] = useState("");
  const [alert, setAlert] = useState("");
  const [watch, setWatch] = useState("");
  const { busy, run, failed } = useSteps(onDone);

  if (!setup.here) {
    return (
      <section aria-label="Connect your broker" className="mx-auto max-w-xl space-y-2 p-4 text-reg text-slate-200">
        <h2 className="text-lg font-semibold text-slate-100">Connect your broker</h2>
        <p>{setup.elsewhere} For your safety, broker keys are typed there and never sent from here.</p>
        <p>In a terminal there:</p>
        <code className={COMMAND}>photontest-live setup</code>
      </section>
    );
  }
  return (
    <div className="mx-auto max-w-xl space-y-4 p-4">
      <form aria-label="Connect your broker" className="space-y-4"
        onSubmit={(e) => { e.preventDefault(); void run(["account", { kind: "paper", key, secret }], ...addressSteps(alert, watch), ["start"]); }}>
        <div>
          <h2 className="text-lg font-semibold text-slate-100">Connect your broker</h2>
          <p className="mt-1 text-reg text-slate-300">Start with a free paper account at Alpaca: real prices, no real money. Nothing trades until you start a script.</p>
        </div>
        <Field label="Paper key" value={key} onChange={setKey} help="In Alpaca, switch to your paper account and create API keys there.">
          <Out to="https://app.alpaca.markets">Open Alpaca</Out>
        </Field>
        <Field label="Paper secret" value={secret} onChange={setSecret} secret help={SAVED} />
        <Addresses setup={setup} alert={alert} watch={watch} setAlert={setAlert} setWatch={setWatch} />
        {failed}
        <button type="submit" disabled={busy || !key.trim() || !secret.trim()} className={PRIMARY}>{busy ? "Checking the keys…" : "Connect"}</button>
      </form>
      <SetupMore setup={setup} onDone={onDone} accountsOnly />
    </div>
  );
}

const SAVED = "Saved on this computer, in a file only you can read.";
const RESTARTS = "After this PhotonLive restarts, which takes about a minute. Do it when no script is about to run.";
const KINDS: [AccountKind, string][] = [["real", "Alpaca, real money"], ["ibkr_paper", "Interactive Brokers, paper"],
  ["ibkr_real", "Interactive Brokers, real money"], ["paper", "Alpaca, paper"]];

function AddAccount({ setup, onDone, onCancel }: { setup: SetupState; onDone: (said: string) => void; onCancel: () => void }) {
  const first = setup.accounts.length === 0; // a script starts on paper, so real money comes second
  const [kind, setKind] = useState<AccountKind>(first ? "ibkr_paper" : "real");
  const [key, setKey] = useState("");
  const [secret, setSecret] = useState("");
  const { busy, run, failed } = useSteps(onDone);
  const real = kind.endsWith("real");
  const ibkr = kind.startsWith("ibkr");
  const choose = (next: AccountKind) => { setKind(next); setKey(""); setSecret(""); };
  return (
    <form aria-label="Add an account" className={`space-y-4 rounded-lg border p-4 ${real ? "border-red-500" : "border-slate-700"}`}
      onSubmit={(e) => { e.preventDefault(); void run(["account", { kind, key, secret }], ["start"]); }}>
      <h2 className="flex flex-wrap items-center gap-2 text-reg font-semibold text-slate-100">Add an account {real && <RealMoney />}</h2>
      <fieldset disabled={busy} className="space-y-1 text-reg text-slate-200">
        <legend className="sr-only">Which account</legend>
        {KINDS.filter(([k]) => !(first && k === "paper")).map(([k, name]) => (
          <label key={k} className="flex min-h-9 items-center gap-2">
            <input type="radio" name="account-kind" checked={kind === k} disabled={first && k.endsWith("real")} onChange={() => choose(k)} />
            <span>{name}{setup.accounts.includes(k) && <span className="text-slate-400"> (connected)</span>}</span>
          </label>
        ))}
        {first && <p className="text-snug text-slate-400">Real money comes after a paper account, because a script starts there.</p>}
      </fieldset>
      {setup.accounts.includes(kind) && <p className="text-snug text-amber-200">This replaces the one that is connected. A script that runs there does not move to another account.</p>}
      {real && <p className="text-reg text-slate-200">Nothing trades there until you start a script with real money.</p>}
      {ibkr ? (
        <>
          <p className="text-reg text-slate-200">TWS or IB Gateway must run on this computer, signed in to this account, with its API on. While it is closed, scripts on this account cannot trade.</p>
          <Field key={kind} label="Account number" value={key} onChange={setKey}
            help={`${real ? "U and digits" : "DU and digits"}. It stands at the top of TWS.`} />
        </>
      ) : (
        <>
          <Field key={kind} label={real ? "Real-money key" : "Paper key"} value={key} onChange={setKey}
            help={`In Alpaca, switch to your ${real ? "real" : "paper"} account and create API keys there.`}>
            <Out to="https://app.alpaca.markets">Open Alpaca</Out>
          </Field>
          <Field label={real ? "Real-money secret" : "Paper secret"} value={secret} onChange={setSecret} secret help={SAVED} />
        </>
      )}
      {!first && <p className="text-snug text-slate-400">{RESTARTS}</p>}
      {failed}
      <div className="flex flex-wrap gap-2">
        <button type="submit" disabled={busy || !key.trim() || (!ibkr && !secret.trim())} className={PRIMARY}>{busy ? "Checking…" : "Add"}</button>
        <button type="button" disabled={busy} onClick={onCancel} className={PLAIN}>Cancel</button>
      </div>
    </form>
  );
}

function Messages({ setup, onDone, onCancel }: { setup: SetupState; onDone: (said: string) => void; onCancel: () => void }) {
  const [alert, setAlert] = useState("");
  const [watch, setWatch] = useState("");
  const { busy, run, failed } = useSteps(onDone);
  const steps = addressSteps(alert, watch);
  const off = (what: "alert" | "watch") => (
    <button type="button" disabled={busy} className={`${LINK} ml-3`} onClick={() => void run([what, { address: "" }], ["start"])}>
      {what === "alert" ? "Stop ringing my phone" : "Stop the watch"}</button>
  );
  return (
    <form aria-label="Messages" className="space-y-4 rounded-lg border border-slate-700 p-4"
      onSubmit={(e) => { e.preventDefault(); void run(...steps, ["start"]); }}>
      <h2 className="text-reg font-semibold text-slate-100">Messages</h2>
      <Addresses setup={setup} alert={alert} watch={watch} setAlert={setAlert} setWatch={setWatch} off={off} />
      <p className="text-snug text-slate-400">An empty field changes nothing. {RESTARTS}</p>
      {failed}
      <div className="flex flex-wrap gap-2">
        <button type="submit" disabled={busy || steps.length === 0} className={PRIMARY}>{busy ? "Saving…" : "Save"}</button>
        <button type="button" disabled={busy} onClick={onCancel} className={PLAIN}>Cancel</button>
      </div>
    </form>
  );
}

/** What can be set up later, quietly: another account, and who tells you when something is wrong. */
export function SetupMore({ setup, onDone, accountsOnly }: { setup: SetupState; onDone: (said: string) => void; accountsOnly?: boolean }) {
  const [open, setOpen] = useState<"account" | "messages" | null>(null);
  const close = () => setOpen(null);
  const done = (said: string) => { close(); onDone(said); };
  if (open === "account") return <AddAccount setup={setup} onDone={done} onCancel={close} />;
  if (open === "messages") return <Messages setup={setup} onDone={done} onCancel={close} />;
  const quiet = "min-h-9 cursor-pointer text-snug text-indigo-300 hover:text-indigo-200";
  return (
    <div className="flex flex-wrap gap-x-4">
      <button type="button" className={quiet} onClick={() => setOpen("account")}>Add an account</button>
      {!accountsOnly && <button type="button" className={quiet} onClick={() => setOpen("messages")}>Messages</button>}
    </div>
  );
}

/** Starts the PhotonLive of this computer and gives on what it said. */
export function StartPhotonLive({ onDone }: { onDone: (said: string) => void }) {
  const { busy, run, failed } = useSteps(onDone);
  return (
    <>
      <button type="button" disabled={busy} onClick={() => void run(["start"])} className={PRIMARY}>{busy ? "Starting…" : "Start PhotonLive"}</button>
      {failed}
    </>
  );
}

/** Keys are saved here and no PhotonLive answers. */
export function StartHere({ setup, onDone }: { setup: SetupState; onDone: (said: string) => void }) {
  return (
    <section aria-label="PhotonLive does not answer" className="mx-auto max-w-xl space-y-3 p-4 text-reg text-slate-200">
      <h2 className="text-lg font-semibold text-slate-100">PhotonLive does not answer</h2>
      {setup.here ? <p>It does not run on this computer now, so no script decides anything.</p>
        : <p>{setup.elsewhere} Check that it is on and that you are connected to it. To start it there:<code className={COMMAND}>photontest-live start</code></p>}
      <div className="flex flex-wrap gap-2">
        {setup.here && <StartPhotonLive onDone={onDone} />}
        <button type="button" onClick={() => onDone("")} className={PLAIN}>Try again</button>
      </div>
    </section>
  );
}
