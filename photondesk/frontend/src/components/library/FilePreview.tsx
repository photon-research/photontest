import type { LibraryEntry } from "@/types/library";

interface Props {
  entry: LibraryEntry;
  onOpen: (entry: LibraryEntry) => void;
}

export default function FilePreview({ entry, onOpen }: Props) {
  return (
    <div className="border-t border-slate-700 p-3 text-tiny">
      <div className="font-semibold text-slate-200 mb-1">{entry.title || entry.name}</div>
      {entry.description && <div className="text-slate-400 mb-2">{entry.description}</div>}
      <div className="flex items-center gap-2 text-mini text-slate-500 mb-2">
        <span className="bg-slate-800 px-1.5 py-0.5 rounded">{entry.file_format?.toUpperCase()}</span>
        {entry.strategy_count != null && (
          <span>{entry.strategy_count === 1 ? "1 strategy" : `${entry.strategy_count} strategies`}</span>
        )}
      </div>
      <button
        type="button"
        onClick={() => onOpen(entry)}
        className="w-full rounded border border-indigo-500/50 bg-indigo-500/10 px-2 py-1.5 text-tiny font-medium text-indigo-300 hover:bg-indigo-500/20 cursor-pointer"
      >
        Open as Session
      </button>
    </div>
  );
}
