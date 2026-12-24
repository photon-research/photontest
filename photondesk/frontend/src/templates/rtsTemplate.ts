// The script a new RTS file starts from. No Import: it runs on the default
// data (Settings, Default data; or PHOTONTEST_DEFAULT_DATA).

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
  return RTS_TEMPLATE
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
