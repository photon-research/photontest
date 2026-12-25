// A report of a saved script run (robustness or signal): one line and Start, then its conclusion, one line per question over
// its card, or else the cards alone. Every word and number comes from the backend; the command line prints the same.

import { useState, type ReactNode } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { ReportAnswer, ReportLine } from "@/api/scriptReports";
import type { useScriptReport } from "@/hooks/useScriptReport";
import ReportPicture from "./ReportPicture";

const BUTTON = "rounded border border-slate-700 px-2 py-0.5 text-mini text-slate-200 hover:border-slate-500 cursor-pointer";
const ENDED: Record<string, string> = { cancelled: "Cancelled.", interrupted: "PhotonDesk was closed while this report ran.", failed: "The report stopped." };

function AnswerCard({ answer }: { answer: ReportAnswer }) {
  const [heads, rows] = answer.table;
  return (
    <section className="min-w-0 space-y-2 rounded border border-slate-800 bg-slate-900/40 p-3" data-testid={`answer-${answer.id}`}>
      <h3 className="text-cozy font-semibold text-slate-200">{answer.title}</h3>
      <p className="text-mini text-slate-400">{answer.how}</p>
      <ReportPicture answer={answer} />
      {rows.length > 0 && (
        <div className="overflow-x-auto" tabIndex={0} role="region" aria-label={`${answer.title}, table`}>
          <table className="text-mini tabular-nums">
            <thead><tr>{heads.map((head, i) => <th key={i} className={`px-2 py-1 font-medium text-slate-400 ${i ? "text-right" : "text-left"}`}>{head}</th>)}</tr></thead>
            <tbody>
              {rows.map((row, r) => (
                <tr key={r} className="border-t border-slate-800">
                  {row.map((cell, i) => <td key={i} className={`px-2 py-1 text-slate-200 ${i ? "text-right font-mono" : "whitespace-pre text-left"}`}>{cell}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {answer.notes.map((note) => <p key={note} className="text-mini text-slate-400">{note}</p>)}
      {answer.look_closer && <p className="border-l-2 border-slate-400 pl-2 text-tiny text-slate-200">look closer: {answer.look_closer}</p>}
    </section>
  );
}

/** One question and its answer; a click shows the numbers behind it. An answer without a line has its title alone. */
function Line({ row, answer }: { row?: ReportLine; answer?: ReportAnswer }) {
  const [open, setOpen] = useState(false);
  const Arrow = open ? ChevronDown : ChevronRight;
  return (
    <details open={open} onToggle={(e) => setOpen(e.currentTarget.open)} className="border-t border-slate-800" data-testid={`line-${row?.id ?? answer?.id}`}>
      <summary className="flex cursor-pointer flex-wrap items-baseline gap-x-3 gap-y-0.5 px-1 py-1.5 text-tiny hover:bg-slate-900/60">
        <span className="flex w-24 shrink-0 items-center gap-1">
          <Arrow size={11} className="text-slate-500" aria-hidden="true" />
          {row && <span className={row.answer === "look closer" ? "rounded border border-amber-500/30 bg-amber-500/10 px-1 font-medium text-amber-300" : "px-1 text-slate-400"}>{row.answer}</span>}
        </span>
        <span className="w-60 shrink-0 text-slate-300">{row?.question ?? answer?.title}</span>
        <span className="min-w-60 flex-1 text-slate-200">{row?.line}</span>
      </summary>
      {/* One reason is the line itself; the card names them when there are more. */}
      {open && answer && <div className="pb-2"><AnswerCard answer={answer.look_closer?.includes("; ") ? answer : { ...answer, look_closer: null }} /></div>}
    </details>
  );
}

interface Props {
  report: ReturnType<typeof useScriptReport>;
  /** What it does and how long it takes. */
  about: string;
  start: () => void;
  /** Beside Start: what to ask about. */
  children?: ReactNode;
}

export default function ScriptReport({ report: { job, error, active, cancel }, about, start, children }: Props) {
  const answers = job?.report?.answers ?? [];
  const conclusion = job?.report?.conclusion;
  const facts = [job?.report?.formula && `${job.report.item}: ${job.report.formula}`, job?.report?.outcome, job?.report?.holdout_note];
  return (
    <div className="space-y-3 p-3">
      <div className="flex flex-wrap items-center gap-2">
        {job === null && <p className="basis-full text-tiny text-slate-400">{about}</p>}
        {children}
        {active
          ? <button type="button" onClick={cancel} className={BUTTON}>Cancel</button>
          : job !== undefined && <button type="button" onClick={start} className={BUTTON}>{job ? "Run again" : "Start"}</button>}
        {active && <span role="status" className="text-mini text-slate-400">{job?.message ?? "Working…"}</span>}
      </div>
      {error && <p role="alert" className="text-tiny text-slate-200">{error}</p>}
      {job && (ENDED[job.status] || job.error) && (
        <p role="status" className="text-tiny text-slate-200">{[ENDED[job.status], job.error, answers.length > 0 && "The answers that were ready stay below."].filter(Boolean).join(" ")}</p>
      )}
      {[...(job?.differs ?? []), ...facts.filter(Boolean)].map((line) => <p key={String(line)} className="text-mini text-slate-300">{line}</p>)}
      {job?.report?.tries && <p className="text-mini text-slate-300" title={job.report.tries_note ?? undefined}>{job.report.tries}</p>}
      {conclusion ? (
        <section data-testid="conclusion">
          <h2 className="text-cozy font-semibold text-slate-200">Does it hold up?</h2>
          <p className="pb-1 text-mini text-slate-400">Look closer marks a weak spot, and the line says which.</p>
          {conclusion.map((row) => <Line key={row.id} row={row} answer={answers.find((answer) => answer.id === row.id)} />)}
          {answers.filter((answer) => !conclusion.some((row) => row.id === answer.id)).map((answer) => <Line key={answer.id} answer={answer} />)}
        </section>
      ) : <div className="@container">
        <div className="grid grid-cols-1 items-start gap-3 @[70rem]:grid-cols-2">{answers.map((answer) => <AnswerCard key={answer.id} answer={answer} />)}</div>
      </div>}
    </div>
  );
}
