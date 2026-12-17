import { describe, it, expect, vi, beforeEach } from "vitest";
import { buildCsv, downloadCsv } from "../csv";

describe("buildCsv", () => {
  it("creates csv with headers and rows", () => {
    const result = buildCsv(["Name", "Value"], [["CAGR", "0.12"], ["Sharpe", "1.4"]]);
    expect(result).toBe("Name,Value\nCAGR,0.12\nSharpe,1.4");
  });

  it("escapes commas in values", () => {
    const result = buildCsv(["Col"], [["hello, world"]]);
    expect(result).toBe('Col\n"hello, world"');
  });

  it("escapes quotes in values", () => {
    const result = buildCsv(["Col"], [['say "hi"']]);
    expect(result).toBe('Col\n"say ""hi"""');
  });

  it("handles empty rows", () => {
    const result = buildCsv(["A", "B"], []);
    expect(result).toBe("A,B");
  });
});

describe("downloadCsv", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("creates and clicks a download link", () => {
    const createObjectURL = vi.fn(() => "blob:url");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    const clickSpy = vi.fn();
    vi.spyOn(document, "createElement").mockReturnValue({
      href: "",
      download: "",
      click: clickSpy,
    } as unknown as HTMLAnchorElement);

    downloadCsv("test.csv", ["A"], [["1"]]);

    expect(createObjectURL).toHaveBeenCalled();
    expect(clickSpy).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:url");
  });
});
