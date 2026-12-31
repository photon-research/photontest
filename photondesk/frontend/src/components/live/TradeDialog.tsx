// "Trade": what the tested script would do on an account, how much money it gets, and one yes. The same window sends a
// changed script and starts one with real money. Every sentence about them is the server's, and what starts is exactly
// the answer on the screen. Without PhotonLive Pro the answer is that of the free check, about the script alone.

import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "@/api/client";
import { checkForLive, listAccounts, tradeScript } from "@/api/live";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import { liveInstalled } from "@/hooks/useLiveInstalled";
import type { LiveAccount, TradeAnswer } from "@/types/live";
import { Problems } from "./CheckList";
import { FIELD, PRIMARY, RealMoney, errorText, parseMoney, sharesText, usd } from "./liveFormat";

const SYMBOLS = 12;
type Ask = Omit<Parameters<typeof tradeScript>[1], "digest" | "accept_terms">;

interface Props {
  sessionId: string;
  /** The script's file: a problem in it links to its line. */
  path: string;
  onClose: () => void;
  /** The script with a problem put right: written to its file and tested again. */
  onFix: (text: string) => void;
  /** The script changed since its test, or the test is an old one. */
  onTest: () => void;
}

/** What a person read before the yes, without the money typed after it. */
const read = (a: TradeAnswer) => JSON.stringify([a.account, a.new, a.changes, a.trades, facts(a), notes(a), a.test_holds?.map((row) => row.symbol)]);
/** The money has a field of its own here. */
const facts = (a: TradeAnswer) => a.summary?.filter(([label]) => label !== "Money");

/** What its test holds has a box of its own, too. */
const notes = (a: TradeAnswer) => a.notes.filter((line) => !line.startsWith("Its test holds"));

/** The first symbols of a long list. */
const short = (text: string) => {
  const parts = text.split(", ");
  return parts.length > SYMBOLS ? `${parts.slice(0, SYMBOLS).join(", ")} and ${parts.length - SYMBOLS} more` : text;
};

/** The amount the server proposes, in whole cents. */
const proposed = (a: TradeAnswer) => a.money === null || a.money === undefined ? "" : (Math.floor(a.money * 100) / 100).toLocaleString("en-US");

const Row = ({ name, children }: { name: string; children: React.ReactNode }) => (
  <div className="flex flex-wrap gap-x-4 gap-y-1 border-t border-slate-700 py-2 text-reg">
    <dt className="w-28 flex-shrink-0 text-slate-400">{name}</dt><dd className="min-w-0 flex-1 basis-56 text-slate-100">{children}</dd>
  </div>
);

export default function TradeDialog({ sessionId, path, onClose, onFix, onTest }: Props) {
  const [answer, setAnswer] = useState<TradeAnswer | null>(null);
  /** What was asked for the answer on the screen: a digest starts only that same request. */
  const [request, setRequest] = useState<Ask>({});
  const [accounts, setAccounts] = useState<LiveAccount[]>([]);
  const [failed, setFailed] = useState<unknown>(null);
  const [missing, setMissing] = useState(false);
  const [busy, setBusy] = useState<"reading" | "starting" | null>("reading");
  const [money, setMoney] = useState("");
  const [again, setAgain] = useState(false);
  const [agreed, setAgreed] = useState(false);
  const [asTest, setAsTest] = useState(false);
  const [wanted, setWanted] = useState<string>();
  const asked = useRef(0);

  const ask = useCallback(async (body: Parameters<typeof tradeScript>[1], work: "reading" | "starting" = "reading") => {
    const mine = ++asked.current;
    setBusy(work);
    setFailed(null);
    try {
      if (!(await liveInstalled())) {
        const { problems, script } = await checkForLive(sessionId);
        if (mine !== asked.current) return null;
        setMissing(true);
        setAnswer({ problems, trades: script?.trades ?? {}, notes: script?.notes ?? [] });
        return null;
      }
      const next = await tradeScript(sessionId, body);
      return mine === asked.current ? next : null; // another account was chosen meanwhile
    } catch (e) {
      if (mine === asked.current) setFailed(e);
      return null;
    } finally {
      if (mine === asked.current) setBusy(null);
    }
  }, [sessionId]);

  const kindOf = (ref?: string) => accounts.find((a) => a.ref === ref)?.kind ?? (ref?.endsWith("real") ? "real" : "paper");
  /** A new question about an account: the money field starts with what the server proposes, for real money with nothing. */
  const look = useCallback(async (account?: string, real = false) => {
    setAgain(false);
    setAgreed(false);
    setAsTest(false);
    setAnswer(null);
    setWanted(account);
    const body: Ask = account ? { account } : {};
    const next = await ask(body);
    if (!next) return;
    setAnswer(next);
    setRequest(body);
    setMoney(real ? "" : proposed(next));
  }, [ask]);
  useEffect(() => {
    void look();
    listAccounts().then((rows) => setAccounts(rows.filter((a) => a.connected)), () => setAccounts([]));
    return () => { asked.current += 1; };
  }, [look]);

  const account = answer?.account ?? wanted;
  const real = kindOf(account) === "real";
  const change = answer?.new === false;
  const same = change && !answer.changes?.length;
  const fine = answer !== null && answer.problems.length === 0;
  const ready = fine && !failed && !missing && !answer.alone;
  const terms = answer?.terms && !answer.terms.accepted ? answer.terms : null;
  const amount = parseMoney(money);
  const typed = !change && answer !== null && money !== proposed(answer);
  const tooMuch = !change && amount !== null && answer?.free !== null && answer?.free !== undefined && amount > answer.free;

  const start = async () => {
    if (!answer) return;
    let [shown, body] = [answer, real && change ? { ...request, money: answer.money ?? undefined } : request]; // real money's yes names its amount
    if (typed || asTest !== !!request.as_the_test) { // the yes is for this: its own answer, its own digest
      body = { account: answer.account, money: typed ? amount ?? undefined : request.money, as_the_test: asTest || undefined };
      const next = await ask(body);
      if (!next) return;
      setAnswer(next);
      setRequest(body);
      setMoney(proposed(next));
      if (next.problems.length || read(next) !== read(answer)) return setAgain(true);
      shown = next;
    }
    const done = await ask({ ...body, digest: shown.digest, ...(terms && { accept_terms: true }) }, "starting");
    if (!done) return;
    if (!done.started) { // something changed since: read it again
      setAnswer(done);
      setRequest(body);
      return setAgain(true);
    }
    window.dispatchEvent(new CustomEvent("photondesk:open-live", { detail: done.id ?? null }));
    onClose();
  };
  const connect = () => {
    window.dispatchEvent(new CustomEvent("photondesk:open-live", { detail: null }));
    onClose();
  };
  const toLine = (where: string) => {
    const [file, line] = where.split(":");
    if (!Number(line) || file !== path.split(/[\\/]/).pop()) return undefined; // an Include, the account, a setting
    return () => {
      const at = { sessionId, line: Number(line), col: 1, end_line: Number(line), end_col: 1 };
      window.dispatchEvent(new CustomEvent("photondesk:rts-jump", { detail: at }));
      onClose();
    };
  };

  const cure = answer?.problems.find((row) => row.fix_text)?.fix_text;
  const untested = !busy && !failed && !!answer?.problems.some((row) => row.where === "the test");
  const name = answer?.name ?? path.split(/[\\/]/).pop()?.replace(/\.rts$/i, "") ?? "this script";
  const status = failed instanceof ApiError ? failed.status : null;
  const message = busy === "starting" ? `${change ? "Changing it" : "Starting"}. This can take a minute, and it goes on if you close this window.`
    : busy ? "Reading the script, the account and the prices. This can take a minute."
    : failed ? status === 503 ? "PhotonLive does not answer." : errorText(failed)
    : !fine ? "Not yet. Fix this first:"
    : missing || answer.alone ? "Live can read this script."
    : same ? "This version trades already. Nothing changes."
    : again ? "Something is different now. Please read it again."
    : change ? "All of this changes at once, or nothing. It keeps its shares."
    : "";
  const rows = (answer && facts(answer)) ?? [["May buy", [...new Set(Object.values(answer?.trades ?? {}).flat())].join(", ")] as [string, string]];
  const details = [
    ...(answer && rows.some(([, text]) => short(text) !== text) ? Object.entries(answer.trades).map(([strategy, list]) => `${strategy}: ${list.join(", ")}`) : []),
    ...(answer?.details ?? []),
  ];
  // A typed amount gets its digest when Start is pressed; real money has none before.
  const canStart = ready && !same && (!terms || agreed) && (typed ? amount !== null && !tooMuch : !!answer.digest);
  return (
    <div data-live-page>
      <ConfirmDialog
        open
        large
        red={real}
        danger={real}
        title={change && !same ? `Use the new version of ${name}?` : `Trade ${name}`}
        message={message}
        working={busy !== null}
        cancelLabel={busy === "starting" ? "Close" : undefined}
        confirmLabel={busy === "starting" ? "Working…" : untested ? "Test again" : !ready ? "Try again" : change ? "Use the new version" : real ? "Start with real money" : "Start on paper"}
        confirmDisabled={busy !== null || (ready && !canStart)}
        onConfirm={missing || same ? undefined : () => { if (untested) { onTest(); onClose(); } else void (ready ? start() : look(account, real)); }}
        onCancel={onClose}
      >
        {(accounts.length > 1 && !missing) ? (
          <fieldset className="mb-3 flex flex-wrap gap-x-5 gap-y-2 text-reg text-slate-200" disabled={busy !== null}>
            <legend className="sr-only">Account</legend>
            {accounts.map((a) => (
              <label key={a.ref} className="flex min-h-9 items-center gap-2 cursor-pointer">
                <input type="radio" name="trade-account" checked={account === a.ref} onChange={() => void look(a.ref, a.kind === "real")} />
                {a.kind === "real" ? <RealMoney /> : "Paper"} <span className="text-slate-400">{a.broker} …{a.number.slice(-4)}</span>
              </label>
            ))}
          </fieldset>
        ) : ready && <p className="mb-3 text-snug text-slate-400">{real ? <RealMoney /> : "On your paper account."}</p>}
        {!busy && !failed && answer && !fine && <Problems rows={answer.problems} link={toLine} />}
        {!busy && !failed && cure && (
          <button type="button" onClick={() => { onFix(cure); onClose(); }} className={`${PRIMARY} mb-4`}>Use Yahoo&apos;s prices and test again</button>
        )}
        {answer && fine && !failed && busy !== "reading" && (
          <div className="mb-4">
            {change && !!answer.changes?.length && (
              <ul aria-label="What changes" className="mb-3 space-y-1 rounded-lg bg-slate-900 px-3 py-2 font-mono text-snug text-slate-100">
                {answer.changes.map((line) => <li key={line} className="whitespace-pre-wrap break-words">{line}</li>)}
              </ul>
            )}
            <dl>
              {ready && !change && (
                <Row name="Money">
                  <label>
                    <span className="sr-only">{real ? "Type the amount to start" : "Money"}</span>
                    $ <input value={money} onChange={(e) => setMoney(e.target.value)} inputMode="decimal" disabled={busy !== null}
                      placeholder={real ? "Type the amount" : ""} className={`${FIELD} w-36 tabular-nums`} />
                  </label>
                  <span className={`ml-2 text-snug ${tooMuch ? "text-red-300" : "text-slate-400"}`}>of {usd(answer.free)} free</span>
                </Row>
              )}
              {ready && change && !same && real && <Row name="Money">{usd(answer.money)}</Row>}
              {rows.filter(([, text]) => text).map(([label, text]) => <Row key={label} name={label}>{short(text)}</Row>)}
            </dl>
            {ready && !change && !!answer.test_holds?.length && (
              <label className="flex cursor-pointer items-start gap-2.5 border-t border-slate-700 py-2.5 text-reg text-slate-100">
                <input type="checkbox" checked={asTest} disabled={busy !== null} onChange={(e) => setAsTest(e.target.checked)} className="mt-1" />
                <span>Its test holds {typed ? answer.test_holds.map((row) => row.symbol).join(", ") : sharesText(answer.test_holds)} today. Buy {answer.test_holds.length > 1 ? "them" : "it"} at the next open too.</span>
              </label>
            )}
            {notes(answer).length > 0 && (
              <ul className="space-y-1 border-t border-slate-700 pt-2 text-snug text-slate-300">
                {notes(answer).map((line) => <li key={line}>{line}</li>)}
              </ul>
            )}
            {ready && !same && terms && (
              <div className="mt-3 border-t border-slate-700 pt-3 text-reg text-slate-100">
                <label className="flex cursor-pointer items-start gap-2.5">
                  <input type="checkbox" checked={agreed} disabled={busy !== null} onChange={(e) => setAgreed(e.target.checked)} className="mt-1" />
                  <span>{terms.say} I accept the terms of live trading.</span>
                </label>
                <a href={terms.link} target="_blank" rel="noopener noreferrer" className="ml-6 text-snug text-indigo-300 underline">Read the terms</a>
              </div>
            )}
            {details.length > 0 && (
              <details className="mt-2 text-snug text-slate-300">
                <summary className="cursor-pointer text-slate-400">Details</summary>
                <ul className="mt-1 max-h-60 space-y-1 overflow-y-auto">{details.map((line) => <li key={line}>{line}</li>)}</ul>
              </details>
            )}
          </div>
        )}
        {!busy && !missing && (status === 503 || answer?.alone || answer?.problems.some((row) => row.where === "account")) && (
          <div className="mb-4 space-y-2 text-reg text-slate-200">
            <p>Your broker account and PhotonLive are on the Live page.</p>
            <button type="button" onClick={connect} className={PRIMARY}>Open Live</button>
          </div>
        )}
        {!busy && missing && (
          <div className="mb-4 space-y-2 text-snug text-slate-300">
            <p>Trading needs PhotonLive Pro, a separate product. It runs on Linux.</p>
            <a href="https://photonresearch.dev" target="_blank" rel="noopener noreferrer" className="text-indigo-300 underline">photonresearch.dev</a>
            <p>Here you can use Orders, beside this button: it writes tomorrow&apos;s order list.</p>
          </div>
        )}
      </ConfirmDialog>
    </div>
  );
}
