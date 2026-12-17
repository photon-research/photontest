import type { DataPreview } from "@/types/data";

interface Props {
  preview: DataPreview;
}

export default function DataPreviewTable({ preview }: Props) {
  return (
    <div className="overflow-auto">
      <table className="w-full text-mini font-mono">
        <thead>
          <tr className="border-b border-slate-700 bg-slate-900/50">
            {preview.columns.map((col) => (
              <th
                key={col}
                className="text-left px-2 py-1 text-slate-400 font-semibold whitespace-nowrap"
              >
                {col}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {preview.rows.map((row, i) => (
            <tr
              key={i}
              className={`border-b border-slate-800/50 ${
                i % 2 === 0 ? "bg-slate-900/30" : ""
              }`}
            >
              {preview.columns.map((col) => (
                <td key={col} className="px-2 py-0.5 text-slate-300 whitespace-nowrap">
                  {row[col] ?? "—"}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="px-2 py-1 text-mini text-slate-500 border-t border-slate-800">
        Showing {preview.rows.length} of {preview.row_count ?? "?"} rows
      </div>
    </div>
  );
}
