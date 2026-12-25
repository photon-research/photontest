// What a book does right now and what is wrong with it: one reading of the server's stored state for the tab, for
// Today's first line, for Problems and for the phone page.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as api from "@/api/live";
import { errorText, faultCode, fmtTime } from "@/components/live/liveFormat";
import type { FaultRuleRow, LiveState } from "@/types/live";

export interface Problem {
  text: string;
  /** Red: a stop is missing, the book stands still, or the server calls it critical. */
  red: boolean;
  /** What PhotonLive does by itself, and what the person does. Unknown for a code this app has no row for. */
  does?: string;
  todo?: string;
  /** The server's own code, for support. */
  code?: string;
}

const STOP_AGAIN = "At its next check it sets the stop again. If the broker does not take it, it closes the position.";

export function problemsNow(state: LiveState, rules: FaultRuleRow[]): Problem[] {
  const found: Problem[] = [];
  const stops = state.protection.symbols.filter((s) => s.status === "missing").map((s) => s.symbol);
  if (stops.length > 0) {
    found.push({ text: `no stop at the broker for ${stops.join(", ")}`, red: true, todo: "Check the position at the broker.",
      does: state.protection.authority === "none" ? "Nothing: it changes no order now." : STOP_AGAIN });
  }
  const codes = state.faults.map(faultCode);
  if (state.kill_switch_active || codes.includes("kill_switch_active")) {
    found.push({ text: "the kill switch is on", red: true, does: "It runs no book: no new orders and no planned exits. Stops at the broker stay.",
      todo: "Turn the kill switch off when you want to trade again, then enable the book." });
  }
  if (state.undecided) {
    found.push({ text: `the run of ${fmtTime(state.undecided)} ${state.undecided_todo ? "did not finish" : "decided nothing"}`, red: !!state.undecided_todo && state.level === "critical",
      does: "Stops at the broker stay. The next run decides again.", todo: state.undecided_todo ?? "Nothing to do." });
  }
  const stands = state.state === "halted" && !codes.includes(faultCode(state.reason));
  for (const reason of stands ? [state.reason || "halted", ...state.faults] : state.faults) {
    const code = faultCode(reason);
    if (code === "kill_switch_active" || (code === "close_run_lost" && state.undecided_todo)) continue; // said above
    const rule = rules.find((row) => row.code === code);
    if (rule ? rule.level === "info" : state.level === "info") continue; // reported only: trading is normal
    const subject = reason.slice(code.length + 1);
    const level = rule?.level ?? state.level;
    const red = level === "critical" || level === "halt";
    const difference = code === "model_broker_drift" ? state.differences?.find((row) => row.symbol === subject) : undefined;
    const first = !rule?.clears.startsWith("auto") ? "" : red ? "Look at the book and the broker now. " : "Nothing to do. ";
    found.push({ text: code.replace(/_/g, " ") + (subject ? ` (${subject})` : ""), code: reason, red, does: rule?.response,
      todo: difference ? difference.say.join(" ")
        : rule && first + rule.clear_rule.replace(/^Operator only: r/, "R") });
  }
  return found.sort((a, b) => Number(b.red) - Number(a.red));
}

export interface LiveNow {
  liveState: LiveState | null;
  /** The last read failed: ``liveState`` is old, and nobody knows what is wrong now. */
  error: string | null;
  /** null: not known now. */
  problems: Problem[] | null;
  refresh: () => void;
}

export function useLiveNow(deploymentId: string, pollIntervalMs: number): LiveNow {
  const [liveState, setLiveState] = useState<LiveState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [rules, setRules] = useState<FaultRuleRow[]>([]);
  const asked = useRef(0);
  const refresh = useCallback(() => {
    const mine = ++asked.current;
    api.getLiveState(deploymentId)
      .then((state) => { if (mine === asked.current) { setLiveState(state); setError(null); } })
      .catch((reason: unknown) => { if (mine === asked.current) setError(errorText(reason)); });
  }, [deploymentId]);
  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, pollIntervalMs);
    return () => { clearInterval(timer); asked.current += 1; };
  }, [refresh, pollIntervalMs]);
  useEffect(() => { api.getFaultTable(deploymentId).then(setRules).catch(() => {}); }, [deploymentId]); // without it the codes still show
  const problems = useMemo(() => (liveState && !error ? problemsNow(liveState, rules) : null), [liveState, error, rules]);
  return { liveState, error, problems, refresh };
}
