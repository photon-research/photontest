// The form that starts a sweep over numbers written in an RTS script: pick
// numbers, pick how to vary them, start. Whole numbers stay whole: a random
// sweep samples the whole numbers in range, even steps round to them, and each
// combination runs at most once.

import { useMemo, useState } from "react";
import type { ScriptNumber, ScriptSweepMode, ScriptSweepRequest } from "@/types/scriptSweep";
import { evenSteps, integerChoices, numberLabel } from "@/utils/scriptSweepStats";

interface Props {
  numbers: ScriptNumber[];
  /** The script file; numbers in other (included) files cannot be jumped to. */
  scriptPath?: string | null;
  busy?: boolean;
  error?: string | null;
  onStart: (request: ScriptSweepRequest) => void;
  /** Show this number in the editor. */
  onJump?: (n: ScriptNumber) => void;
}

const MODES: { mode: ScriptSweepMode; label: string; hint: string }[] = [
  { mode: "random", label: "Random", hint: "Pick values at random within ± the percent, for every chosen number at once." },
  { mode: "pct", label: "Even steps", hint: "Try evenly spaced values from minus to plus the percent; every combination of the chosen numbers. Whole numbers stay whole." },
  { mode: "list", label: "My values", hint: "Type the values to try for each chosen number; every combination." },
];

const field = "bg-slate-900 border border-slate-700 rounded px-1.5 py-0.5 text-tiny text-slate-200 font-mono";

function parseList(text: string): number[] {
  return text.split(/[\s,;]+/).filter(Boolean).map(Number).filter(Number.isFinite);
}

export default function SweepForm({ numbers, scriptPath, busy, error, onStart, onJump }: Props) {
  const [chosen, setChosen] = useState<string[]>([]);
  const [mode, setMode] = useState<ScriptSweepMode>("random");
  const [pct, setPct] = useState(20);
  const [n, setN] = useState(10);
  const [seed, setSeed] = useState(1);
  const [workers, setWorkers] = useState(2);
  const [lists, setLists] = useState<Record<string, string>>({});

  const toggle = (name: string) =>
    setChosen((c) => (c.includes(name) ? c.filter((x) => x !== name) : [...c, name]));

  const variants = useMemo(() => {
    if (chosen.length === 0) return 0;
    if (mode === "random") {
      // Whole numbers only: the grid is finite and each combination runs once.
      let grid = 1;
      for (const name of chosen) {
        const written = numbers.find((x) => x.name === name)?.value;
        const whole = written === undefined ? null : integerChoices(written, pct);
        if (!whole) return n;
        grid *= whole.length;
      }
      return Math.min(n, grid);
    }
    if (mode === "pct") {
      if (n > 10000) return n;
      return chosen.reduce((p, name) => p * evenSteps(numbers.find((x) => x.name === name)?.value ?? 0, pct, n).length, 1);
    }
    return chosen.reduce((p, name) => p * parseList(lists[name] ?? "").length, 1);
  }, [chosen, mode, n, lists, numbers, pct]);

  const tooMany = variants > 10000;
  const canStart = chosen.length > 0 && variants > 0 && !tooMany && !busy;

  const start = () => {
    const request: ScriptSweepRequest = { numbers: chosen, mode, seed, workers };
    if (mode === "list") {
      request.values = Object.fromEntries(chosen.map((name) => [name, parseList(lists[name] ?? "")]));
    } else {
      request.pct = pct;
      request.n = n;
      if (mode === "random") {
        const values: Record<string, number[]> = {};
        for (const name of chosen) {
          const written = numbers.find((x) => x.name === name)?.value;
          const whole = written === undefined ? null : integerChoices(written, pct);
          if (whole) values[name] = whole;
        }
        if (Object.keys(values).length) request.values = values;
      }
    }
    onStart(request);
  };

  return (
    <div className="flex flex-col gap-2" data-testid="sweep-form">
      <div className="text-mini text-slate-500">
        Choose numbers from the script and how to change them. Each variant is the script with those numbers
        replaced, run in full.
      </div>
      <div className="max-h-48 overflow-y-auto rounded border border-slate-800">
        <table className="w-full text-tiny" aria-label="Numbers in the script">
          <thead className="sticky top-0 bg-slate-900 text-slate-500">
            <tr>
              <th className="w-6" />
              <th className="text-left px-1.5 py-0.5 font-normal">Number</th>
              <th className="text-right px-1.5 py-0.5 font-normal">Written</th>
              <th className="text-left px-1.5 py-0.5 font-normal">Where</th>
              {mode === "list" && <th className="text-left px-1.5 py-0.5 font-normal">Values to try</th>}
            </tr>
          </thead>
          <tbody>
            {numbers.map((num) => {
              const { label, where } = numberLabel(num);
              const checked = chosen.includes(num.name);
              const inScript = !scriptPath || num.file === scriptPath;
              return (
                <tr key={num.name} className={`border-t border-slate-800 ${checked ? "bg-slate-800/50" : ""}`} data-number={num.name}>
                  <td className="text-center">
                    <input type="checkbox" checked={checked} onChange={() => toggle(num.name)} aria-label={`Vary ${label}`} />
                  </td>
                  <td className="px-1.5 py-0.5 text-slate-300 font-mono">{label}</td>
                  <td className="px-1.5 py-0.5 text-right font-mono text-slate-200">{num.value}</td>
                  <td className="px-1.5 py-0.5">
                    {onJump && inScript ? (
                      <button type="button" className="text-accent hover:underline cursor-pointer" onClick={() => onJump(num)} title="Show this number in the script">
                        {where}
                      </button>
                    ) : (
                      <span className="text-slate-500" title={num.file}>{inScript ? where : `${num.file.split(/[\\/]/).pop()} ${where}`}</span>
                    )}
                  </td>
                  {mode === "list" && (
                    <td className="px-1.5 py-0.5">
                      {checked && (
                        <input
                          className={`${field} w-40`}
                          value={lists[num.name] ?? ""}
                          placeholder={`e.g. ${num.value}, ${num.value * 2}`}
                          aria-label={`Values to try for ${label}`}
                          onChange={(e) => setLists((l) => ({ ...l, [num.name]: e.target.value }))}
                        />
                      )}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 text-tiny text-slate-400">
        <div role="radiogroup" aria-label="How to change the numbers" className="flex gap-1">
          {MODES.map((m) => (
            <button
              key={m.mode}
              type="button"
              role="radio"
              aria-checked={mode === m.mode}
              title={m.hint}
              onClick={() => setMode(m.mode)}
              className={`px-2 py-0.5 rounded border cursor-pointer ${mode === m.mode ? "border-accent text-slate-100 bg-slate-800" : "border-slate-700 text-slate-400 hover:text-slate-200"}`}
            >
              {m.label}
            </button>
          ))}
        </div>
        {mode !== "list" && (
          <label className="flex items-center gap-1" title="How far from the written value to go, in percent of it">
            Range ±
            <input type="number" min={0} className={`${field} w-14`} value={pct} onChange={(e) => setPct(Math.max(0, Number(e.target.value)))} aria-label="Range in percent" />
            %
          </label>
        )}
        {mode !== "list" && (
          <label className="flex items-center gap-1" title={mode === "random" ? "How many variants to run" : "How many values per number, including both ends"}>
            {mode === "random" ? "Variants" : "Steps"}
            <input type="number" min={1} max={10000} className={`${field} w-16`} value={n} onChange={(e) => setN(Math.max(1, Math.round(Number(e.target.value))))} aria-label={mode === "random" ? "Number of variants" : "Steps per number"} />
          </label>
        )}
        {mode === "random" && (
          <label className="flex items-center gap-1" title="The same seed picks the same variants again">
            Seed
            <input type="number" className={`${field} w-14`} value={seed} onChange={(e) => setSeed(Math.round(Number(e.target.value)))} aria-label="Random seed" />
          </label>
        )}
        <label className="flex items-center gap-1" title="How many variants run at the same time (1 to 4)">
          At once
          <input type="number" min={1} max={4} className={`${field} w-10`} value={workers} onChange={(e) => setWorkers(Math.min(4, Math.max(1, Math.round(Number(e.target.value)))))} aria-label="Variants run at once" />
        </label>
        <span className={tooMany ? "text-negative" : "text-slate-500"}>
          {chosen.length === 0 ? "Choose at least one number" : tooMany ? `${variants} variants: too many (10,000 at most)` : `${variants} variant${variants === 1 ? "" : "s"}`}
        </span>
        <button
          type="button"
          disabled={!canStart}
          onClick={start}
          className="ml-auto px-3 py-1 rounded bg-accent text-white text-tiny font-medium disabled:opacity-40 cursor-pointer disabled:cursor-not-allowed"
          data-testid="sweep-start"
        >
          {busy ? "Starting…" : "Start sweep"}
        </button>
      </div>
      {error && <div className="text-tiny text-negative" role="alert">{error}</div>}
    </div>
  );
}
