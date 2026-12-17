import { describe, expect, it } from "vitest";
import { barTimeText, formatSessionLabel, sessionDateLookup } from "../sessionDate";

// CME hourly: the Sunday 17:00 bar opens Monday's session (2025-01-06).
const AXIS = {
  dates: ["2025-01-03 15:00:00", "2025-01-05 17:00:00", "2025-01-05 18:00:00", "2025-01-06 09:00:00"],
  session_labels: [20250103, 20250106, 20250106, 20250106],
};

describe("sessionDateLookup", () => {
  it("is null for daily runs (no session labels)", () => {
    expect(sessionDateLookup({ dates: AXIS.dates })).toBeNull();
    expect(sessionDateLookup({ dates: AXIS.dates, session_labels: [] })).toBeNull();
    expect(sessionDateLookup({ dates: AXIS.dates, session_labels: [20250103] })).toBeNull();
    expect(sessionDateLookup(undefined)).toBeNull();
  });

  it("maps a bar index to its session's trading date", () => {
    const of = sessionDateLookup(AXIS)!;
    expect(of(1)).toBe("2025-01-06");
    expect(of("ignored", 0)).toBe("2025-01-03");
    expect(of(99)).toBeNull();
  });

  it("maps a timestamp to its session's trading date, whatever the separator", () => {
    const of = sessionDateLookup(AXIS)!;
    expect(of("2025-01-05 17:00:00")).toBe("2025-01-06");
    expect(of("2025-01-05T18:00:00")).toBe("2025-01-06");
    expect(of("2025-01-04 12:00:00")).toBeNull();
  });
});

describe("formatting", () => {
  it("dashes 8-digit session ids", () => {
    expect(formatSessionLabel(20250106)).toBe("2025-01-06");
    expect(formatSessionLabel("2025-01-06")).toBe("2025-01-06");
  });
  it("drops seconds from bar times", () => {
    expect(barTimeText("2025-01-05 17:00:00")).toBe("2025-01-05 17:00");
    expect(barTimeText("2025-01-05T17:00:00-05:00")).toBe("2025-01-05 17:00-05:00");
    expect(barTimeText("2025-01-05 17:30:15")).toBe("2025-01-05 17:30:15");
  });
});
