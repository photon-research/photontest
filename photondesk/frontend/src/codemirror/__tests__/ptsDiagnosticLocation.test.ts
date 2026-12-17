import { describe, it, expect } from "vitest";
import { ptsDiagnosticLine } from "../ptsDiagnosticLocation";
import type { SessionDiagnostic } from "@/types/session";

const SOURCE = [
  "Portfolio: Demo",
  "    Capital: 100000",
  "",
  "Strategy: Momentum",
  "    EntrySetup: C > ma_20",
  "    ExitRule: rsi_14 > 70",
  "",
  "Strategy: MeanRev",
  "    EntrySetup: rsi_14 < 30",
].join("\n");

function diag(path: string, message = "boom"): SessionDiagnostic {
  return { level: "error", path, message };
}

describe("ptsDiagnosticLine", () => {
  it("maps a strategy field path to the field line within that strategy", () => {
    // strategies[0].entry_setup -> first strategy's EntrySetup (line 5, 1-based)
    expect(ptsDiagnosticLine(SOURCE, diag("strategies[0].entry_setup"))).toBe(5);
  });

  it("resolves the correct strategy index for the second strategy", () => {
    // strategies[1].entry_setup -> second strategy's EntrySetup (line 9)
    expect(ptsDiagnosticLine(SOURCE, diag("strategies[1].entry_setup"))).toBe(9);
  });

  it("maps a bare strategy index to its Strategy: header", () => {
    expect(ptsDiagnosticLine(SOURCE, diag("strategies[1]"))).toBe(8);
  });

  it("maps a top-level field path (name) to the Portfolio header", () => {
    expect(ptsDiagnosticLine(SOURCE, diag("name"))).toBe(1);
  });

  it("maps a portfolio field path to its field line", () => {
    expect(ptsDiagnosticLine(SOURCE, diag("initial_capital"))).toBe(2);
  });

  it("returns null when the path cannot be located", () => {
    expect(ptsDiagnosticLine(SOURCE, diag("strategies[0].nonexistent_field"))).toBeNull();
    expect(ptsDiagnosticLine(SOURCE, diag(""))).toBeNull();
  });
});
