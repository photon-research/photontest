// The script a new RTS file starts from. No Import: it runs on the default
// data (Settings, Default data; or PHOTONTEST_DEFAULT_DATA).

import trend from "../../../../photontest/quickstart/trend_200_days.rts?raw";
import dip from "../../../../photontest/quickstart/buy_the_dip.rts?raw";
import rotation from "../../../../photontest/quickstart/etf_rotation.rts?raw";

/** Short scripts that work as they are, the files `photontest quickstart` leaves too. The first line says what each does. */
export const READY_SCRIPTS = Object.entries({ "trend_200_days.rts": trend, "buy_the_dip.rts": dip, "etf_rotation.rts": rotation })
  .map(([name, text]) => ({ name, text, says: text.split("\n", 1)[0].replace(/^\/\/ /, "") }));

export const NEW_RTS_EVENT = "photondesk:new-rts-script";

/** Optional detail of NEW_RTS_EVENT: start the script on this data file, or on Yahoo prices of these symbols. */
export interface NewRtsRequest {
  dataFile?: string;
  symbols?: string[];
  name?: string;
}

export const RTS_TEMPLATE = `// New strategy. Ctrl+S saves the file, Ctrl+Enter runs a Test.
// No Import section: the script runs on your default data (Settings, Default data).

Settings:
    AccountSize: 100000
    AccountType: Cash
    StartDate: Earliest
    EndDate: Latest
    BarSize: Daily

Data:
    Fast: MA(C, 20)
    Slow: MA(C, 100)

Strategy: TrendLong
    Side: Long
    EntrySetup: Fast > Slow
    ExitRule: Fast < Slow
    QtyType: Percent
    Quantity: 20
    MaxPositions: 5
`;

/** The script lines that read free daily Yahoo prices of these symbols. */
export function yahooImport(symbols: string[]): string {
  return `Import:
    DataSource: Yahoo
    IncludeList: ${symbols.join(", ")}
`;
}

/** The template on Yahoo prices instead of the default data. */
export function rtsTemplateForYahoo(symbols: string[]): string {
  const listed = symbols.every((symbol) => /^[A-Z]{1,5}$/.test(symbol)); // not BTC-USD or 7203.T
  return (listed ? RTS_TEMPLATE.replace("AccountType: Cash\n", "AccountType: Cash\n    Calendar: NYSE\n") : RTS_TEMPLATE)
    .replace(
      "// No Import section: the script runs on your default data (Settings, Default data).",
      "// It reads free daily prices from Yahoo Finance: split and dividend adjusted, saved after the first download.",
    )
    .replace("Settings:\n", `${yahooImport(symbols)}\nSettings:\n`);
}

/** The template reading one data file (Settings: DataFile) instead of the default data. */
export function rtsTemplateFor(dataFile: string): string {
  return RTS_TEMPLATE
    .replace(
      "// No Import section: the script runs on your default data (Settings, Default data).",
      "// It reads the data file named in Settings (DataFile). Set BarSize to match the data.",
    )
    .replace("Settings:\n", `Settings:\n    DataFile: ${dataFile}\n`);
}

/** A file name for a new script from a dataset name ("spy daily.csv" -> "spy_daily.rts"). */
export function scriptNameFor(dataName: string): string {
  const stem = dataName.replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9_-]+/g, "_").replace(/^_+|_+$/g, "");
  return `${stem || "new_strategy"}.rts`;
}
