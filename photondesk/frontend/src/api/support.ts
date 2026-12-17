export interface SupportBundleDownload {
  blob: Blob;
  filename: string;
}

function attachmentFilename(header: string | null): string {
  const match = header?.match(/filename="?([^";]+)"?/i);
  return match?.[1] ?? "photontest-support.zip";
}

export async function createSupportBundle(): Promise<SupportBundleDownload> {
  const response = await fetch("/api/support/bundle", { method: "POST" });
  if (!response.ok) {
    throw new Error(`Support bundle failed (${response.status})`);
  }
  return {
    blob: await response.blob(),
    filename: attachmentFilename(response.headers.get("content-disposition")),
  };
}
