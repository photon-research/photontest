import { useEffect, useState } from "react";
import { getSession } from "@/api/sessions";
import type { PortfolioConfig } from "@/types/portfolio";
import type { RemovedEngineOption } from "@/types/session";

interface Props {
  sessionId: string;
  config: PortfolioConfig;
  onSave: (config: PortfolioConfig) => Promise<unknown>;
}

/**
 * B17: a saved session may hold engine options removed in 0.10. The run would
 * drop result-equivalent values and reject the rest, so surface both on open
 * and let the user remove them. Only keys still present in the loaded config
 * are shown, so the banner clears itself once they are saved away.
 */
export default function RemovedOptionsBanner({ sessionId, config, onSave }: Props) {
  const [removed, setRemoved] = useState<RemovedEngineOption[]>([]);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let cancelled = false;
    getSession(sessionId)
      .then((s) => { if (!cancelled) setRemoved(s.removed_engine_options ?? []); })
      .catch(() => {});
    return () => { cancelled = true; };
  }, [sessionId]);

  const options = config.engine_options ?? {};
  const present = removed.filter((item) => item.key in options);
  if (present.length === 0) return null;
  const equivalent = present.filter((item) => item.result_equivalent);
  const changed = present.filter((item) => !item.result_equivalent);

  const drop = async (items: RemovedEngineOption[]) => {
    const next = { ...options };
    for (const item of items) delete next[item.key];
    setSaving(true);
    try {
      await onSave({ ...config, engine_options: next });
    } finally {
      setSaving(false);
    }
  };

  const button =
    "px-2 py-0.5 text-mini font-medium rounded text-white cursor-pointer disabled:opacity-50 disabled:cursor-default";

  return (
    <div className="px-3 py-2 border-b bg-amber-950/50 border-amber-800 flex items-start gap-2">
      <div className="flex-1 min-w-0">
        <div className="text-tiny font-semibold text-amber-400 mb-0.5">
          This session uses engine options removed in 0.10
        </div>
        {equivalent.length > 0 && (
          <div className="text-mini text-amber-400">
            Same results without them:{" "}
            {equivalent.map((item) => `${item.key}=${JSON.stringify(item.value)}`).join(", ")}.
          </div>
        )}
        {changed.length > 0 && (
          <ul className="list-disc list-inside">
            {changed.map((item) => (
              <li key={item.key} className="text-mini text-red-400">
                {item.key}={JSON.stringify(item.value)}: runs fail until it is removed, and results will
                change. Remove it and recheck the results.
              </li>
            ))}
          </ul>
        )}
      </div>
      <div className="flex items-center gap-1.5 flex-shrink-0">
        {equivalent.length > 0 && (
          <button
            type="button"
            disabled={saving}
            onClick={() => void drop(equivalent)}
            className={`${button} bg-amber-700 hover:bg-amber-600`}
          >
            Drop result-equivalent values
          </button>
        )}
        {changed.length > 0 && (
          <button
            type="button"
            disabled={saving}
            onClick={() => void drop(changed)}
            className={`${button} bg-red-800 hover:bg-red-700`}
          >
            Remove and accept new behaviour
          </button>
        )}
      </div>
    </div>
  );
}
