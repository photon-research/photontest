import { expect, it } from "vitest";
import { signalItems } from "../signalItems";

it("lists every strategy's score and condition, one taken from a template too, then the Data and Library items", () => {
  const text = `Data:
    Score: ROC(C, 21) // EntrySetup: no
Template: Fund
    EntrySetup: Score > 0
Strategy: A
    Using: Fund
    SetupScore: Score
Benchmark: SPY
    EntrySetup: 1
Strategy: B
    Using: Fund
`;
  expect(signalItems(text)).toEqual(["A.SetupScore", "A.EntrySetup", "B.EntrySetup", "Score"]);
  expect(signalItems("")).toEqual([]);
});
