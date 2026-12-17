import { useState } from "react";

import { createSupportBundle } from "@/api/support";
import { downloadBlob } from "@/utils/download";


export default function SupportSection() {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const create = async () => {
    setBusy(true);
    setError(null);
    try {
      const result = await createSupportBundle();
      downloadBlob(result.filename, result.blob);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Support bundle failed");
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="space-y-1">
      <h3 className="text-mini font-semibold text-slate-400 uppercase tracking-wider">Support</h3>
      <p className="text-micro leading-relaxed text-slate-500">
        Creates a redacted local diagnostic ZIP. It reads no raw files or environment
        variables and never uploads anything.
      </p>
      <button
        type="button"
        onClick={create}
        disabled={busy}
        className="rounded border border-line-strong bg-surface-2 px-2 py-0.5 text-mini text-slate-300 hover:border-slate-600 cursor-pointer disabled:opacity-50"
      >
        {busy ? "Creating…" : "Create support bundle"}
      </button>
      {error && <p role="alert" className="mt-1 text-mini text-negative">{error}</p>}
    </section>
  );
}
