import { apiDelete, apiGet, apiPost } from "./client";

/** Share a run by link (photontest share): the page lives at photonresearch.dev/r/<id>. */
export interface ShareOptions {
  with_script: boolean;
  hide_symbols: boolean;
  public: boolean;
  title: string | null;
  /** The page look: paper, as photonresearch.dev (default), or dark. */
  theme: "paper" | "dark";
}

export interface SharePreview {
  /** The plain list of what goes out, as the command line shows it. */
  preview: string;
  /** Fingerprint of the exact page data; the upload must name it. */
  digest: string;
  payload: { title: string } & Record<string, unknown>;
  /** The link picture chat apps show, as a data URL; null where Pillow is missing. */
  card: string | null;
}

export interface ShareMade {
  id: string;
  url: string;
  public: boolean;
  /** A badge line for READMEs and posts, linking to the page. */
  markdown: string;
}

export async function previewShare(sessionId: string, runId: string, options: ShareOptions): Promise<SharePreview> {
  return apiPost<SharePreview>(`/sessions/${sessionId}/runs/${runId}/share/preview`, options);
}

export async function uploadShare(
  sessionId: string, runId: string, options: ShareOptions & { digest: string },
): Promise<ShareMade> {
  return apiPost<ShareMade>(`/sessions/${sessionId}/runs/${runId}/share`, options, { timeoutMs: 60_000 });
}

export async function listShares(): Promise<{ id: string; url: string; title: string }[]> {
  return apiGet(`/shares`);
}

export async function deleteShare(id: string): Promise<void> {
  return apiDelete(`/shares/${encodeURIComponent(id)}`);
}
