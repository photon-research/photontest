import { describe, it, expect } from "vitest";
import { fuzzyRank } from "../fuzzyRank";

interface Item {
  label: string;
  keywords?: string[];
}

const key = (i: Item) => [i.label, ...(i.keywords ?? [])];

describe("fuzzyRank", () => {
  it("returns all items in original order for an empty query", () => {
    const items: Item[] = [{ label: "Bravo" }, { label: "Alpha" }, { label: "Charlie" }];
    const ranked = fuzzyRank("", items, key);
    expect(ranked.map((r) => r.item.label)).toEqual(["Bravo", "Alpha", "Charlie"]);
    expect(ranked.every((r) => r.score === 0)).toBe(true);
  });

  it("returns all items for a whitespace-only query", () => {
    const items: Item[] = [{ label: "Alpha" }, { label: "Beta" }];
    const ranked = fuzzyRank("   ", items, key);
    expect(ranked).toHaveLength(2);
  });

  it("ranks 'rec runs' so 'Open Recent Runs' is the top match", () => {
    const items: Item[] = [
      { label: "Open Data Explorer", keywords: ["data", "files"] },
      { label: "Open Recent Runs", keywords: ["runs", "history"] },
      { label: "Run Backtest", keywords: ["execute"] },
      { label: "Reconnect Source" },
    ];
    const ranked = fuzzyRank("rec runs", items, key);
    expect(ranked[0].item.label).toBe("Open Recent Runs");
  });

  it("filters out items that do not subsequence-match", () => {
    const items: Item[] = [{ label: "Alpha" }, { label: "Beta" }, { label: "Gamma" }];
    const ranked = fuzzyRank("zz", items, key);
    expect(ranked).toHaveLength(0);
  });

  it("prefers contiguous/prefix matches over scattered ones", () => {
    const items: Item[] = [
      { label: "Compare Sessions" }, // 'com' is a contiguous prefix
      { label: "Clone Of Mine" }, // 'c..o..m' scattered
    ];
    const ranked = fuzzyRank("com", items, key);
    expect(ranked[0].item.label).toBe("Compare Sessions");
  });

  it("matches against keyword fallbacks but ranks label matches higher", () => {
    const items: Item[] = [
      { label: "Toggle Agent Panel", keywords: ["chat", "ai"] },
      { label: "Chat History", keywords: [] },
    ];
    const ranked = fuzzyRank("chat", items, key);
    // Both match; "Chat History" matches on the label (prefix) and should win
    // over the keyword-only match on "Toggle Agent Panel".
    expect(ranked[0].item.label).toBe("Chat History");
    expect(ranked.map((r) => r.item.label)).toContain("Toggle Agent Panel");
  });

  it("supports a single-string keyFn", () => {
    const items: Item[] = [{ label: "Open Live" }, { label: "Open Recent" }];
    const ranked = fuzzyRank("live", items, (i) => i.label);
    expect(ranked).toHaveLength(1);
    expect(ranked[0].item.label).toBe("Open Live");
  });
});
