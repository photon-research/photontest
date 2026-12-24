import type { QualityReport } from "@/api/data";

const SHOWN = 20;

/** What looks wrong in a file's prices: the same findings and words as `photontest data check`. */
export default function DataQualityPanel({ report }: { report: QualityReport }) {
  const count = (n: number, unit = "symbol") => `${n.toLocaleString()} ${unit}${n === 1 ? "" : "s"}`;
  const number = (value: number | null) => value?.toLocaleString(undefined, { maximumSignificantDigits: 6 }) ?? "none";
  return (
    <div className="p-3 space-y-4 text-tiny">
      <p className="text-slate-400">
        {count(report.symbols)}, {report.bars.toLocaleString()} bars, {report.first} to {report.last}
      </p>
      {[true, false].map((wrong) => {
        const findings = report.findings.filter((finding) => finding.wrong === wrong);
        if (!findings.length) return wrong && <p key="none" className="text-slate-200">Nothing looks wrong.</p>;
        return (
          <section key={String(wrong)} className="space-y-3">
            <h3 className="font-semibold text-slate-200">{wrong ? "Looks wrong" : "Good to know"}</h3>
            {findings.map((finding) => (
              <div key={finding.title} className="bg-slate-800 rounded px-3 py-2">
                <div className="text-slate-200">{finding.title}: {count(finding.count, finding.unit)}</div>
                <p className="text-slate-400 mb-1">{finding.meaning}</p>
                <table className="font-mono text-slate-300">
                  <tbody>
                    {finding.rows.slice(0, SHOWN).map((row) => (
                      <tr key={row.name}>
                        <td className="pr-4 align-top">{row.name}</td>
                        <td>{row.text}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {finding.rows.length > SHOWN && <p className="text-slate-500">and {(finding.count - SHOWN).toLocaleString()} more</p>}
              </div>
            ))}
          </section>
        );
      })}
      {report.notes.map((note) => <p key={note} className="text-slate-500">{note}</p>)}
      <table aria-label="Numbers in each column" className="w-full text-right text-slate-300">
        <thead className="text-slate-500">
          <tr>{["Column", "Filled", "Lowest", "Highest", "Average"].map((head) => <th key={head} className="font-normal first:text-left">{head}</th>)}</tr>
        </thead>
        <tbody>
          {Object.entries(report.columns).map(([name, column]) => (
            <tr key={name}>
              <td className="text-left">{name}</td>
              {[column.filled, column.lowest, column.highest, column.average].map((value, k) => <td key={k}>{number(value)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
