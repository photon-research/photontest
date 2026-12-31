import { useState } from "react";
import { getLiveTrades } from "@/api/live";
import { downloadCsv } from "@/utils/csv";
import { errorText } from "./liveFormat";

/** A script's round trips as a file, for a spreadsheet or "Compare with a file"; below it what is not known. */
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
      <button type="button" onClick={() => void download()} disabled={busy} className="text-indigo-400 hover:text-indigo-300 cursor-pointer disabled:opacity-50">Strategy trades (CSV)</button>
      <span className="ml-2">For tax use your broker&apos;s statement.</span>
      {said.length > 0 && <span role="status" className="ml-2">{said.join(" ")}</span>}
    </div>
  );
}
