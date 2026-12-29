// The results after tax of a script with TaxRates in Settings: four numbers and the table by year. Its line is on the equity chart.
import DataTable, { type DataColumn } from "@/components/common/DataTable";
import { AFTER_TAX_AMOUNTS, afterTaxNote, afterTaxNumbers } from "@/utils/afterTax";
import { money } from "@/utils/metricFormat";
import type { AfterTax as Taxed } from "@/types/run";

type Year = Taxed["years"][number];
const COLUMNS: DataColumn<Year>[] = [
  { key: "year", label: "Year", align: "left", value: (r) => r.year, text: (r) => String(r.year), numFmt: "0" },
  ...AFTER_TAX_AMOUNTS.map(([key, label]): DataColumn<Year> => ({ key, label, value: (r) => r[key], text: (r) => money(r[key]) })),
];

export default function AfterTax({ taxed, simulatedUntil }: { taxed: Taxed; simulatedUntil?: string }) {
  return (
    <section className="border-t border-slate-800 px-3 py-2" data-testid="after-tax" aria-label="After tax">
      <h3 className="text-tiny font-medium text-slate-300">After tax</h3>
      <div className="flex flex-wrap gap-x-6 gap-y-1 py-1">
        {afterTaxNumbers(taxed).map(([label, value]) => (
          <div key={label}>
            <div className="text-mini text-slate-400">{label}</div>
            <div className="text-reg font-semibold tabular-nums text-slate-100">{value}</div>
          </div>
        ))}
      </div>
      <DataTable columns={COLUMNS} rows={taxed.years} rowKey={(r) => String(r.year)} ariaLabel="After tax by year" />
      <div className="pt-1 text-mini text-slate-500">{afterTaxNote(taxed, simulatedUntil)}</div>
    </section>
  );
}
