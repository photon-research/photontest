import { describe, expect, it } from "vitest";
import { tableMatrix, tableXlsxSheet } from "@/components/common/DataTable";
import { metricColumn } from "../metricColumn";
import { FALLBACK_REGISTRY } from "../metricRegistry";

const KEYS = ["CAGR", "MaxDD", "Sharpe", "ProfitFactor", "Trades", "PctWins", "Final Equity"];
const ROW: Record<string, number> = {
  CAGR: 0.12345, MaxDD: -0.2, Sharpe: 1.234, ProfitFactor: 1.5, Trades: 1607, PctWins: 0.5555, "Final Equity": 123456.78,
};
const columns = KEYS.map((key) => metricColumn<Record<string, number>>(FALLBACK_REGISTRY, key, (row) => row[key]));

describe("metricColumn", () => {
  it("speaks plainly on screen", () => {
    expect(columns.map((c) => c.label)).toEqual(["Per year", "Worst fall", "Sharpe", "Profit factor", "Trades", "Winners", "Account"]);
    expect(columns.map((c) => c.text(ROW)).slice(4, 6)).toEqual([(1607).toLocaleString(), "55.5%"]);
  });

  it("gives a copied or saved table the names and numbers it always had", () => {
    const [names, values] = tableMatrix(columns, [ROW]);
    expect(names).toEqual(KEYS);
    expect(values.slice(4, 6)).toEqual(["1607", "55.55%"]);
    expect(tableXlsxSheet("Runs", columns, [ROW]).columns.map((c) => c.header)).toEqual(KEYS);
  });
});
