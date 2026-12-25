// A trade file beside this run: since when they differ, and why. The file and the answer are gone when the window closes.

import { useId, useState, type DragEvent } from "react";
import { compareRunWithFile, type ComparedOrder, type FileComparison } from "@/api/runs";
import { tableMatrix, type DataColumn } from "@/components/common/DataTable";
import { downloadCsv } from "@/utils/csv";
import { errorText } from "@/utils/libraryFiles";
import { price } from "@/utils/metricFormat";
import type { RunResult } from "@/types/run";

const PAGE = 500;
const day = (value: string | null) => value?.slice(0, 10) ?? "";
const number = (value: number | null) => value === null ? "-"
  : Math.abs(value) >= 1 ? value.toLocaleString(undefined, { maximumFractionDigits: 4 }) : price(Number(value.toPrecision(4)));
const numbers = (label: string, key: "shares_f" | "price_f" | "shares_r" | "price_r"): DataColumn<ComparedOrder> =>
  ({ key, label, text: (row) => number(row[key]), fileText: (row) => String(row[key] ?? "") });

const NUMBERS = [numbers("File shares", "shares_f"), numbers("File price", "price_f"), numbers("Run shares", "shares_r"), numbers("Run price", "price_r")];
const FILE_COLUMNS: DataColumn<ComparedOrder>[] = [
  { key: "strategy", label: "Strategy", text: (row) => row.strategy },
  { key: "day_f", label: "File day", text: (row) => day(row.day_f) }, { key: "day_r", label: "Run day", text: (row) => day(row.day_r) },
  { key: "symbol", label: "Symbol", text: (row) => row.symbol }, { key: "side", label: "Side", text: (row) => (row.side > 0 ? "buy" : "sell") },
  ...NUMBERS, { key: "differs", label: "Different", text: (row) => (row.differs ? "yes" : "no") },
];

/** The button and its window; nothing for a run that kept no trades. */
export default function CompareFile({ run, className }: { run: RunResult; className: string }) {
  const [open, setOpen] = useState(false);
  if (run.status !== "completed" || !run.equity_series || !(run.trades?.length || run.target?.fills?.length)) return null;
  return (
    <>
      <button type="button" onClick={() => setOpen(true)} className={`text-mini cursor-pointer ${className}`} data-testid="results-compare-file"
        title="Since when do the trades of RealTest or a broker differ from this run, and why">
        Compare with a file
      </button>
      {open && <CompareFileDialog run={run} onClose={() => setOpen(false)} />}
    </>
  );
}

function CompareFileDialog({ run, onClose }: { run: RunResult; onClose: () => void }) {
  const titleId = useId();
  const [busy, setBusy] = useState<string | null>(null);
  const [answer, setAnswer] = useState<FileComparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [all, setAll] = useState(false);
  const [onlyDifferent, setOnlyDifferent] = useState(false);
  const [shown, setShown] = useState(PAGE);

  const compare = async (file: File | undefined) => {
    if (!file || busy) return;
    setBusy(file.name);
    setAnswer(null);
    setError(null);
    setAll(false);
    setShown(PAGE);
    try {
      setAnswer(await compareRunWithFile(run.session_id, run.id, { name: file.name, text: await file.text() }));
    } catch (e) {
      setError(errorText(e));
    } finally {
      setBusy(null);
    }
  };
  const drop = (event: DragEvent) => {
    event.preventDefault();
    void compare(event.dataTransfer.files[0]);
  };

  const first = answer?.first == null ? null : answer.orders[answer.first];
  const chosen = !answer ? [] : all ? answer.orders.filter((row) => row.differs || !onlyDifferent)
    : answer.first === null ? [] : answer.orders.slice(Math.max(answer.first - 2, 0), answer.first + 3);
  const several = new Set(answer?.orders.map((row) => row.strategy)).size > 1;
  const quiet = "text-tiny text-slate-400 hover:text-slate-200 cursor-pointer";

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onClose}>
      <div role="dialog" aria-modal="true" aria-labelledby={titleId} data-testid="compare-file-dialog"
        className="bg-slate-800 border border-slate-700 rounded-lg p-4 w-[760px] max-w-[95vw] max-h-[90vh] flex flex-col gap-3 shadow-xl"
        onClick={(e) => e.stopPropagation()} onDragOver={(e) => e.preventDefault()} onDrop={drop} onKeyDown={(e) => e.key === "Escape" && onClose()}>
        <h3 id={titleId} className="text-cozy font-semibold text-slate-200">Compare run {run.run_number} with a file</h3>
        {answer && <p className="text-cozy text-slate-100" data-testid="compare-file-line">{answer.line}</p>}
        {error && <p className="text-mini text-slate-100" role="alert">{error}</p>}
        {answer && <ul className="text-mini text-slate-400 space-y-0.5">{answer.notes.map((note) => <li key={note}>{note}</li>)}</ul>}
        {chosen.length > 0 && (
          <div className="min-h-0 overflow-auto rounded border border-slate-700" tabIndex={0} role="region" aria-label="Orders of the file and of the run">
            <table className="w-full text-tiny">
              <thead className="sticky top-0 bg-slate-900 text-slate-300">
                <tr>
                  <th scope="col" className="px-1.5 sm:px-2 py-1 font-semibold text-left">Order</th>
                  {NUMBERS.map((c) => <th key={c.key} scope="col" className="px-1.5 sm:px-2 py-1 font-semibold text-right">{c.label}</th>)}
                </tr>
              </thead>
              <tbody>
                {chosen.slice(0, shown).map((row, i) => (
                  <tr key={i} aria-current={row === first || undefined} title={row.differs ? "Different" : undefined}
                    className={`border-t border-slate-700 ${row === first ? "bg-amber-500/20 text-slate-100" : row.differs ? "text-amber-300" : "text-slate-300"}`}>
                    <td className="px-1.5 sm:px-2 py-1">
                      <span className="inline-block w-20 whitespace-nowrap">{day(row.day)}</span>{" "}
                      <span className="inline-block w-7">{row.side > 0 ? "buy" : "sell"}</span>{" "}
                      <span className="inline-block">{row.symbol}</span>
                      {several && <span className="inline-block sm:ml-3">{row.strategy}</span>}
                      {row.late !== 0 && <span className="inline-block sm:ml-3">file {day(row.day_f)}</span>}
                    </td>
                    {NUMBERS.map((c) => <td key={c.key} className="px-1.5 sm:px-2 py-1 whitespace-nowrap text-right font-mono tabular-nums">{c.text(row)}</td>)}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        {answer && (
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <button type="button" onClick={() => setAll(!all)} className={quiet}>{all ? "Show less" : `Show all orders (${answer.orders.length.toLocaleString()})`}</button>
            {all && first && (
              <label className="flex items-center gap-1.5 text-tiny text-slate-300">
                <input type="checkbox" checked={onlyDifferent} onChange={(e) => setOnlyDifferent(e.target.checked)} />
                Only different ones ({answer.orders.filter((row) => row.differs).length.toLocaleString()})
              </label>
            )}
            {chosen.length > shown && <button type="button" onClick={() => setShown(shown + PAGE)} className={quiet}>Show {PAGE} more</button>}
            <button type="button" className={quiet} onClick={() => {
              const [head, ...rows] = tableMatrix(FILE_COLUMNS, answer.orders);
              downloadCsv(`compared-run-${run.run_number}.csv`, head, rows);
            }}>Download as CSV</button>
          </div>
        )}
        <label className={`block rounded border border-dashed border-slate-600 px-3 text-center text-mini text-slate-300 focus-within:border-indigo-400 ${answer || error ? "py-1.5" : "py-6"} ${busy ? "opacity-60" : "cursor-pointer hover:border-slate-400"}`}>
          {busy ? `Comparing with ${busy}...` : answer || error ? "Drop or choose another file" : "Drop a CSV file here, or choose one: a trade list of RealTest or PhotonTest, Alpaca's account activities, or any table with a day, a symbol, buy or sell, shares and a price"}
          <input type="file" accept=".csv,.txt,text/csv" className="sr-only" disabled={!!busy} aria-label="Trade file"
            onChange={(e) => { void compare(e.target.files?.[0]); e.target.value = ""; }} />
        </label>
        <div className="flex justify-end">
          <button type="button" onClick={onClose} className="px-3 py-1 text-tiny text-slate-200 rounded border border-slate-600 hover:border-slate-400 cursor-pointer">Close</button>
        </div>
      </div>
    </div>
  );
}
