// What the result page and the saved report say of a script with TaxRates in Settings (photontest.metrics.after_tax).
import { money, pctRaw } from "@/utils/metricFormat";
import type { AfterTax } from "@/types/run";

export const afterTaxNumbers = (taxed: AfterTax): [string, string][] => [
  ["Annual return after tax", taxed.annual_return_pct === null ? "—" : pctRaw(taxed.annual_return_pct)],
  ["Worst fall after tax", taxed.max_drawdown_pct === null ? "—" : pctRaw(taxed.max_drawdown_pct)],
  ["Tax paid", money(taxed.tax_paid)],
  ["Tax still due if all were sold", money(taxed.tax_if_sold)],
];

/** The amounts of a year's row. */
export const AFTER_TAX_AMOUNTS = [
  ["gain_short", "Gain up to 1 year"], ["gain_long", "Gain over 1 year"], ["carried_loss", "Loss carried on"], ["tax", "Tax"],
] as const;

/** `simulatedUntil`: the last day of simulated history in the run's data. */
export const afterTaxNote = ({ rates: [short, long], dates }: AfterTax, simulatedUntil?: string): string =>
  `${short === long ? `${short}% on all gains` : `${short}% on gains held up to one year and on short sales, ${long}% on longer ones`}. `
  + "The tax of a year is taken on its last trading day; the real payment is later. Interest counts as a gain up to 1 year. "
  + `Dividends count as part of a trade's gain.${simulatedUntil && dates[0] <= simulatedUntil ? " These numbers are of the whole test, simulated days included." : ""}`;
