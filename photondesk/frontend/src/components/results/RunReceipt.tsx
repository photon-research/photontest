import { Clipboard } from "lucide-react";
import { useState } from "react";

interface Props {
  receipt: Record<string, unknown>;
}

export default function RunReceipt({ receipt }: Props) {
  const [copied, setCopied] = useState(false);
  const text = JSON.stringify(receipt, null, 2);

  async function copyReceipt() {
    await navigator.clipboard.writeText(text);
    setCopied(true);
  }

  return (
    <details className="border-t border-slate-800 px-3 py-2 text-tiny">
      <summary className="cursor-pointer text-slate-300">Reproducibility receipt</summary>
      <div className="mt-2 flex justify-end">
        <button
          type="button"
          onClick={() => void copyReceipt()}
          className="inline-flex items-center gap-1 rounded border border-slate-700 px-2 py-1 text-slate-400 hover:text-slate-200"
        >
          <Clipboard size={11} aria-hidden="true" />
          {copied ? "Copied" : "Copy receipt"}
        </button>
      </div>
      <pre className="mt-2 max-h-72 overflow-auto whitespace-pre-wrap rounded bg-slate-950 p-2 text-micro text-slate-400">
        {text}
      </pre>
    </details>
  );
}
