// The benchmark to compare the run with, picked after the run: none, a common
// ETF or any symbol the backend has prices for. One choice for each script.

import { useRef, useState, type FormEvent } from "react";
import { useBenchmarkStore, type BenchmarkAnswer } from "@/stores/benchmarkStore";

const PRESETS = ["SPY", "QQQ", "DIA", "IWM"];
/** The backend's rule for a symbol, upper case. */
const SYMBOL = /^[$^A-Z0-9][A-Z0-9.^$=_-]{0,31}$/;

// Values of the list that are no symbol (symbols have no lower case).
const SAVED = "saved";
const NONE = "none";
const OTHER = "other";

const FIELD = "pointer-coarse:min-h-[40px] rounded border border-slate-700 bg-slate-900 px-1.5 py-0.5 text-mini text-slate-300";

interface Props {
  /** The portfolio the choice is for. */
  sessionId: string;
  /** The benchmark that shows: chosen, or SPY by itself. Undefined: the saved one, if any. */
  symbol: string | null | undefined;
  /** Name of the benchmark saved with the run; null when it has none. */
  saved: string | null;
  /** The numbers of the shown period. */
  state: BenchmarkAnswer;
  /** The first trade day, when it comes after the first bar shown: the run's numbers and the symbol's count from there. */
  since?: string | null;
}

export default function BenchmarkPicker({ sessionId, symbol, saved, state, since }: Props) {
  const setSymbol = (next: string | null | undefined) => useBenchmarkStore.getState().setSymbol(sessionId, next);
  // The symbol box: null while it is closed.
  const [text, setText] = useState<string | null>(null);
  const [invalid, setInvalid] = useState(false);
  const listRef = useRef<HTMLSelectElement>(null);

  const closeBox = () => {
    setText(null);
    setInvalid(false);
    // The box is gone: the keyboard goes on from the list.
    listRef.current?.focus();
  };
  const choose = (value: string) => {
    if (value === OTHER) { setText(""); return; }
    closeBox();
    setSymbol(value === SAVED ? undefined : value === NONE ? null : value);
  };
  const submit = (event: FormEvent) => {
    event.preventDefault();
    const typed = (text ?? "").trim().toUpperCase();
    if (!SYMBOL.test(typed)) { setInvalid(true); return; }
    closeBox();
    setSymbol(typed);
  };

  const value = text !== null ? OTHER : symbol ?? (symbol === undefined && saved !== null ? SAVED : NONE);
  const metrics = symbol ? state.answer?.benchmark_metrics : undefined;
  const source = symbol ? state.answer?.source : null;

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-2" data-testid="benchmark-picker">
      <label className="inline-flex items-center gap-2" title={source ? `${symbol} prices from ${source}` : "Compare this run with buying and holding a symbol"}>
        <span className="text-mini uppercase tracking-wider text-slate-500">Benchmark</span>
        <select ref={listRef} value={value} onChange={(e) => choose(e.target.value)} className={`${FIELD} max-w-[160px] cursor-pointer`}>
          {saved !== null && <option value={SAVED}>{saved ? `${saved} (as saved)` : "As saved"}</option>}
          <option value={NONE}>None</option>
          {PRESETS.map((s) => <option key={s} value={s}>{s}</option>)}
          {symbol && !PRESETS.includes(symbol) && <option value={symbol}>{symbol}</option>}
          <option value={OTHER}>Other symbol...</option>
        </select>
      </label>
      {text !== null && (
        <form onSubmit={submit} className="inline-flex items-center gap-1" onKeyDown={(e) => { if (e.key === "Escape") { e.stopPropagation(); closeBox(); } }}>
          <input
            autoFocus
            aria-label="Benchmark symbol"
            aria-invalid={invalid}
            autoCapitalize="characters"
            autoComplete="off"
            spellCheck={false}
            placeholder="GLD"
            value={text}
            onChange={(e) => { setText(e.target.value); setInvalid(false); }}
            className={`${FIELD} w-24 uppercase`}
          />
          <button type="submit" className={`${FIELD} cursor-pointer hover:text-slate-100`}>Show</button>
        </form>
      )}
      {/* Always in the page, so a screen reader hears each change. */}
      <span role="status" className="min-w-0 text-mini text-slate-500" data-testid="benchmark-status">
        {invalid
          ? <span className="text-negative">A symbol has no spaces: letters, numbers and . ^ $ = _ - only, 32 at most.</span>
          : !symbol ? null
            : state.loading ? `Loading ${symbol}...`
              : state.error ? <span className="text-negative">Could not load {symbol}: {state.error}</span>
                : metrics?.diagnostic || (metrics?.status === "unavailable" ? `No numbers for ${symbol} in this period.`
                  : metrics && since ? <span title={`The numbers of the run and of ${symbol} count from the first trade day`}>both since {since}</span> : null)}
      </span>
    </div>
  );
}
