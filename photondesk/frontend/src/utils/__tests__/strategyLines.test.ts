import { describe, expect, it } from "vitest";
import { growth } from "@/utils/returns";
import { riskScale, scaled } from "../strategyLines";

const line = (...returns: (number | null)[]) => ({ returns, added: false });
const account = line(0, 0.02, -0.02, 0.02, -0.02);

describe("riskScale", () => {
  it("makes a quiet strategy move as much as the account", () => {
    expect(riskScale(line(0, 0.01, -0.01, 0.01, -0.01), account, 0, 4)).toBeCloseTo(2);
  });
  it("makes a wild one move less", () => {
    expect(riskScale(line(0, 0.04, -0.04, 0.04, -0.04), account, 0, 4)).toBeCloseTo(0.5);
  });
  it("counts only the bars shown, and skips missing ones", () => {
    expect(riskScale(line(0.5, 0.01, null, 0.01, -0.01), line(-0.5, 0.02, null, 0.02, -0.02), 1, 4)).toBeCloseTo(2);
  });
  it("does not blow up a cash reserve, and leaves a strategy that never moved alone", () => {
    expect(riskScale(line(0, 0.0001, 0, 0.0001, 0), account, 0, 4)).toBe(10);
    expect(riskScale(line(0, 0, 0, 0, 0), account, 0, 4)).toBe(1);
  });
});

describe("scaled", () => {
  it("multiplies each return, and never loses more than everything", () => {
    expect(scaled(line(0, 0.01, null, -0.3), 4).returns).toEqual([0, 0.04, null, -1]);
    expect(growth(scaled(line(0, -0.3, 0.1), 4))).toEqual([100, 0, 0]);
  });
  it("adds up where the account adds up", () => {
    expect(growth(scaled({ returns: [0, 0.1, -0.3], added: true }, 4))).toEqual([100, 140, 20]);
  });
});
