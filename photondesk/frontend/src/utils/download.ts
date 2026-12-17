/**
 * Trigger a browser download of an in-memory text payload (L13).
 *
 * Used by the "Export Code" action to save a generated standalone `.py` script.
 * Kept generic (any text + MIME type) so other text exports can reuse it.
 */
export function downloadTextFile(
  filename: string,
  text: string,
  mime = "text/plain;charset=utf-8;",
): void {
  const blob = new Blob([text], { type: mime });
  downloadBlob(filename, blob);
}

/** Trigger a browser download without changing an existing binary payload. */
export function downloadBlob(filename: string, blob: Blob): void {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  URL.revokeObjectURL(url);
}
