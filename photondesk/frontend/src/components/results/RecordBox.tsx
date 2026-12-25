// "Record it on the next Test": one tick box beside the view its answer is shown in. Off unless ticked; a Test that
// records more is slower.

import { createContext, useContext } from "react";

const RECORD = {
  include_pnl_attribution: {
    label: "P&L breakdown", testId: "rts-record-pnl",
    title: "The next Test also records P&L by long/short, StatsGroup and strategy. The run is slower.",
  },
  include_refused_entries: {
    label: "Refused entries", testId: "rts-record-refused",
    title: "The next Test also records the entries the caps refused. The run is slower.",
  },
  // An engine option: rules that read MAE and MFE see it too, so nothing else may switch it on.
  track_excursions: {
    label: "Best and worst point", testId: "rts-record-excursions",
    title: "Tests also record how far each trade went against you and in your favor (the Worst point and Best point columns). The run is slower.",
  },
} as const;

export type RecordKey = keyof typeof RECORD;

interface NextTest {
  on: Partial<Record<RecordKey, boolean>>;
  set: (key: RecordKey, on: boolean) => void;
  /** Test the script on its days set aside, with the reason. */
  openDays?: (reason: string, again: boolean) => void;
  /** Test a frozen script on today's prices. */
  showFollow?: (name: string) => void;
  /** The runs changed on the server: read them again. */
  refresh?: () => void;
}

/** What the next Test records, and how to change it; null where no script Test follows. */
export const RecordContext = createContext<NextTest | null>(null);

/** `hint`: say what the box is for, where the view is empty without it. */
export default function RecordBox({ what, hint = false }: { what: RecordKey; hint?: boolean }) {
  const record = useContext(RecordContext);
  if (!record) return null;
  const { label, title, testId } = RECORD[what];
  return (
    <>
    {hint && <span>Tick the box and press Test to see them here (the run is slower).</span>}
    <label className="inline-flex items-center gap-1 whitespace-nowrap text-mini text-slate-400 cursor-pointer select-none" title={title}>
      <input type="checkbox" checked={!!record.on[what]} onChange={(e) => record.set(what, e.target.checked)} data-testid={testId} className="accent-indigo-500" />
      {label} on the next Test
    </label>
    </>
  );
}
