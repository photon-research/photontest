// A line diff (from the backend's difflib groups): two line-number columns,
// −/+ marks, and ⋯ where unchanged lines are skipped.

export interface DiffLine {
  op: "same" | "del" | "add" | "gap";
  a?: number | null;
  b?: number | null;
  text?: string;
}

const LINE_STYLE = {
  same: "text-slate-400",
  del: "bg-red-950/50 text-red-200",
  add: "bg-emerald-950/50 text-emerald-200",
} as const;

export default function LineDiffView({ lines }: { lines: DiffLine[] }) {
  return (
    <pre className="overflow-x-auto rounded border border-slate-800 bg-slate-950 py-1 font-mono text-[11.5px] leading-[1.45]">
      {lines.map((line, i) =>
        line.op === "gap" ? (
          <div key={i} className="px-2 text-slate-500">⋯</div>
        ) : (
          <div key={i} data-op={line.op} className={`flex ${LINE_STYLE[line.op]}`}>
            <span className="w-9 flex-shrink-0 select-none pr-1 text-right text-slate-500">{line.a ?? ""}</span>
            <span className="w-9 flex-shrink-0 select-none pr-1 text-right text-slate-500">{line.b ?? ""}</span>
            <span className="w-4 flex-shrink-0 select-none text-center">{line.op === "del" ? "−" : line.op === "add" ? "+" : " "}</span>
            <span className="whitespace-pre pr-2">{line.text}</span>
          </div>
        ),
      )}
    </pre>
  );
}
