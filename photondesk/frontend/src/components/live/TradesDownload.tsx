import { useState } from "react";
import { getLiveTrades } from "@/api/live";
import { downloadCsv } from "@/utils/csv";
import { errorText } from "./liveFormat";

/** The deployment's round trips as a file, for a spreadsheet, a tax tool or "Compare with a file"; below it what is not known. */
export default function TradesDownload({ deploymentId, name }: { deploymentId: string; name: string }) {
  const [said, setSaid] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);

  const download = async () => {
    setBusy(true);
    try {
      const { columns, rows, notes } = await getLiveTrades(deploymentId);
      downloadCsv(`trades-${name}.csv`, columns, rows.map((row) => columns.map((column) => String(row[column] ?? ""))));
      const open = rows.filter((row) => row.exit_time === null).length;
      setSaid([`Closed: ${rows.length - open}. Still open: ${open}.`, ...notes]);
    } catch (error) {
      setSaid([errorText(error)]);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="mt-1 text-mini text-slate-400">
      <button type="button" onClick={() => void download()} disabled={busy} className="text-indigo-400 hover:text-indigo-300 cursor-pointer disabled:opacity-50">Trades as CSV</button>
      {said.length > 0 && <span role="status" className="ml-2">{said.join(" ")}</span>}
    </div>
  );
}
