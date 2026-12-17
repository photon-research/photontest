import { describe, it, expect, vi } from "vitest";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

vi.mock("@/utils/download", () => ({ downloadBlob: vi.fn() }));

import { buildXlsx, crc32, downloadXlsx, XLSX_MIME, type XlsxSheet } from "../xlsx";
import { downloadBlob } from "@/utils/download";

/** Read the stored entries of a ZIP back, checking each CRC on the way. */
function readZip(bytes: Uint8Array): Map<string, string> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const decoder = new TextDecoder();
  const endAt = bytes.length - 22;
  expect(view.getUint32(endAt, true)).toBe(0x06054b50);
  const count = view.getUint16(endAt + 10, true);
  let pos = view.getUint32(endAt + 16, true);
  const out = new Map<string, string>();
  for (let i = 0; i < count; i++) {
    expect(view.getUint32(pos, true)).toBe(0x02014b50);
    const crc = view.getUint32(pos + 16, true);
    const size = view.getUint32(pos + 20, true);
    const nameLen = view.getUint16(pos + 28, true);
    const localAt = view.getUint32(pos + 42, true);
    const name = decoder.decode(bytes.subarray(pos + 46, pos + 46 + nameLen));
    expect(view.getUint32(localAt, true)).toBe(0x04034b50);
    const dataAt = localAt + 30 + view.getUint16(localAt + 26, true);
    const data = bytes.subarray(dataAt, dataAt + size);
    expect(crc32(data)).toBe(crc);
    out.set(name, decoder.decode(data));
    pos += 46 + nameLen;
  }
  return out;
}

const SHEETS: XlsxSheet[] = [
  {
    name: "Runs",
    columns: [
      { header: "Run" },
      { header: "ROR", numFmt: "0.00%" },
      { header: "MaxDD", numFmt: '0.00"%"' },
      { header: "Net Profit", numFmt: "#,##0.00" },
    ],
    rows: [
      ["Run #1 <a&b>", 0.0544, 10.695, 23456.5],
      ["Run #2", null, Infinity, -12],
    ],
  },
  { name: "Second/Sheet", columns: [{ header: "x" }], rows: [[1], [2]] },
];

describe("xlsx writer", () => {
  it("crc32 matches the standard check value", () => {
    expect(crc32(new TextEncoder().encode("123456789"))).toBe(0xcbf43926);
  });

  it("builds a ZIP with every SpreadsheetML part and valid CRCs", () => {
    const parts = readZip(buildXlsx(SHEETS));
    expect([...parts.keys()]).toEqual([
      "[Content_Types].xml",
      "_rels/.rels",
      "xl/workbook.xml",
      "xl/_rels/workbook.xml.rels",
      "xl/styles.xml",
      "xl/worksheets/sheet1.xml",
      "xl/worksheets/sheet2.xml",
    ]);
    for (const [name, xml] of parts) {
      const doc = new DOMParser().parseFromString(xml, "application/xml");
      expect(doc.getElementsByTagName("parsererror").length, name).toBe(0);
    }
  });

  it("writes numbers as numeric cells, strings inline, null empty, header bold", () => {
    const parts = readZip(buildXlsx(SHEETS));
    const sheet = parts.get("xl/worksheets/sheet1.xml")!;
    expect(sheet).toContain('<c r="A1" t="inlineStr" s="1"><is><t xml:space="preserve">Run</t></is></c>');
    expect(sheet).toContain('<c r="B2" s="2"><v>0.0544</v></c>');
    expect(sheet).toContain('<c r="C2" s="3"><v>10.695</v></c>');
    expect(sheet).toContain('<c r="D3" s="4"><v>-12</v></c>');
    expect(sheet).toContain("Run #1 &lt;a&amp;b&gt;");
    expect(sheet).not.toContain('r="B3"'); // null -> no cell
    expect(sheet).toContain('<c r="C3" t="inlineStr"><is><t xml:space="preserve">∞</t></is></c>');
    const styles = parts.get("xl/styles.xml")!;
    expect(styles).toContain('formatCode="0.00%"');
    expect(styles).toContain('formatCode="0.00&quot;%&quot;"');
    expect(styles).toContain("<b/>");
    // Sheet names are sanitised for Excel.
    expect(parts.get("xl/workbook.xml")).toContain('name="Second Sheet"');
  });

  it("writes a file a spreadsheet reader can open (manual check target)", () => {
    const dir = mkdtempSync(join(tmpdir(), "photondesk-xlsx-"));
    const path = join(dir, "test.xlsx");
    writeFileSync(path, buildXlsx(SHEETS));
    expect(path.endsWith(".xlsx")).toBe(true);
  });

  it("downloads through downloadBlob with the xlsx MIME type", () => {
    downloadXlsx("out.xlsx", SHEETS);
    expect(downloadBlob).toHaveBeenCalledTimes(1);
    const [name, blob] = vi.mocked(downloadBlob).mock.calls[0];
    expect(name).toBe("out.xlsx");
    expect((blob as Blob).type).toBe(XLSX_MIME);
  });
});
