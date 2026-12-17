import { describe, it, expect, vi, beforeEach } from "vitest";
import { downloadBlob, downloadTextFile } from "../download";

describe("downloadTextFile", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("creates a blob URL, clicks a download link, and revokes the URL", () => {
    const createObjectURL = vi.fn(() => "blob:url");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    const link = { href: "", download: "", click: vi.fn() };
    vi.spyOn(document, "createElement").mockReturnValue(
      link as unknown as HTMLAnchorElement,
    );

    downloadTextFile("strategy.py", "print('hi')\n", "text/x-python");

    expect(createObjectURL).toHaveBeenCalled();
    expect(link.download).toBe("strategy.py");
    expect(link.click).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:url");
  });

  it("downloads an existing blob without rewriting it", () => {
    const createObjectURL = vi.fn(() => "blob:zip");
    const revokeObjectURL = vi.fn();
    vi.stubGlobal("URL", { createObjectURL, revokeObjectURL });
    const link = { href: "", download: "", click: vi.fn() };
    vi.spyOn(document, "createElement").mockReturnValue(
      link as unknown as HTMLAnchorElement,
    );
    const blob = new Blob(["zip"], { type: "application/zip" });

    downloadBlob("support.zip", blob);

    expect(createObjectURL).toHaveBeenCalledWith(blob);
    expect(link.download).toBe("support.zip");
    expect(link.click).toHaveBeenCalled();
    expect(revokeObjectURL).toHaveBeenCalledWith("blob:zip");
  });
});
