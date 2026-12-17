import type { JournalEntry } from "@/types/journal";

const TYPE_COLORS: Record<string, string> = {
  note: "bg-slate-500/20 text-slate-400",
  hypothesis: "bg-indigo-500/20 text-indigo-300",
  observation: "bg-amber-500/20 text-amber-300",
  conclusion: "bg-emerald-500/20 text-emerald-300",
};

interface Props {
  entry: JournalEntry;
  onEdit: (entry: JournalEntry) => void;
  onDelete: (entryId: string) => void;
}

export default function JournalEntryCard({ entry, onEdit, onDelete }: Props) {
  const typeColor = TYPE_COLORS[entry.entry_type] ?? TYPE_COLORS.note;
  const date = new Date(entry.created_at);
  const dateStr = date.toLocaleDateString(undefined, {
    month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });

  return (
    <div className="border border-slate-800 rounded-lg p-3 mb-2">
      {/* Header */}
      <div className="flex items-center gap-2 mb-1">
        <span className="text-tiny font-semibold text-slate-200 flex-1 truncate">
          {entry.title}
        </span>
        <span className={`px-1.5 py-0 rounded-full text-micro ${typeColor}`}>
          {entry.entry_type}
        </span>
        {entry.run_id ? (
          <span className="px-1.5 py-0 rounded-full border border-indigo-500/40 text-micro text-indigo-300">
            Run
          </span>
        ) : (
          <span className="px-1.5 py-0 rounded-full border border-slate-600 text-micro text-slate-400">
            Session
          </span>
        )}
        <span className="text-micro text-slate-500">{dateStr}</span>
      </div>
      {/* Content */}
      <div className="text-tiny text-slate-300 whitespace-pre-wrap mb-2">
        {entry.content}
      </div>
      {/* Footer */}
      <div className="flex gap-2">
        <button
          onClick={() => onEdit(entry)}
          className="text-mini text-slate-500 hover:text-slate-300 cursor-pointer"
        >
          Edit
        </button>
        <button
          onClick={() => onDelete(entry.id)}
          className="text-mini text-slate-500 hover:text-red-400 cursor-pointer"
        >
          Delete
        </button>
      </div>
    </div>
  );
}
