import { useState, useEffect, useMemo } from "react";
import { useJournalStore } from "@/stores/journalStore";
import JournalEntryCard from "./JournalEntryCard";
import ConfirmDialog from "@/components/common/ConfirmDialog";
import type { JournalEntry, JournalEntryType } from "@/types/journal";

const ENTRY_TYPES: JournalEntryType[] = ["note", "hypothesis", "observation", "conclusion"];

interface Props {
  sessionId: string;
  runId: string | null;
}

export default function JournalTab({ sessionId, runId }: Props) {
  const { entries, loading, fetchEntries, createEntry, updateEntry, deleteEntry } = useJournalStore();
  const [typeFilter, setTypeFilter] = useState<string>("all");
  const [showCreate, setShowCreate] = useState(false);
  const [editingEntry, setEditingEntry] = useState<JournalEntry | null>(null);
  const [deleteConfirm, setDeleteConfirm] = useState<string | null>(null);

  // Form state
  const [formTitle, setFormTitle] = useState("");
  const [formContent, setFormContent] = useState("");
  const [formType, setFormType] = useState<JournalEntryType>("note");
  const [formSessionLevel, setFormSessionLevel] = useState(false);

  useEffect(() => {
    fetchEntries(sessionId, runId ?? undefined);
  }, [sessionId, runId, fetchEntries]);

  const filtered = useMemo(() => {
    if (typeFilter === "all") return entries;
    return entries.filter((e) => e.entry_type === typeFilter);
  }, [entries, typeFilter]);

  const resetForm = () => {
    setFormTitle("");
    setFormContent("");
    setFormType("note");
    setFormSessionLevel(false);
    setShowCreate(false);
    setEditingEntry(null);
  };

  const handleCreate = async () => {
    if (!formTitle.trim() && !formContent.trim()) return;
    await createEntry(sessionId, {
      title: formTitle,
      content: formContent,
      entry_type: formType,
      run_id: formSessionLevel ? null : runId,
    });
    resetForm();
  };

  const handleEdit = (entry: JournalEntry) => {
    setEditingEntry(entry);
    setFormTitle(entry.title);
    setFormContent(entry.content);
    setFormType(entry.entry_type as JournalEntryType);
    setShowCreate(true);
  };

  const handleUpdate = async () => {
    if (!editingEntry) return;
    await updateEntry(sessionId, editingEntry.id, {
      title: formTitle,
      content: formContent,
      entry_type: formType,
    });
    resetForm();
  };

  const handleDelete = async () => {
    if (!deleteConfirm) return;
    await deleteEntry(sessionId, deleteConfirm);
    setDeleteConfirm(null);
  };

  if (loading) {
    return (
      <div className="h-full flex items-center justify-center text-tiny text-slate-500">
        Loading journal...
      </div>
    );
  }

  return (
    <div className="h-full flex flex-col">
      {/* Top bar */}
      <div className="flex items-center gap-2 px-3 py-1.5 border-b border-slate-800 flex-shrink-0">
        <button
          onClick={() => {
            resetForm();
            setShowCreate(true);
          }}
          className="px-2 py-0.5 text-mini bg-indigo-500 text-white rounded hover:bg-indigo-400 cursor-pointer"
        >
          New Entry
        </button>
        <select
          value={typeFilter}
          onChange={(e) => setTypeFilter(e.target.value)}
          className="bg-slate-900 border border-slate-700 rounded px-2 py-0.5 text-tiny text-slate-300 outline-none focus:border-indigo-500"
        >
          <option value="all">All</option>
          {ENTRY_TYPES.map((t) => (
            <option key={t} value={t}>{t.charAt(0).toUpperCase() + t.slice(1)}</option>
          ))}
        </select>
        <span className="ml-auto text-mini text-slate-500">
          {filtered.length} {filtered.length === 1 ? "entry" : "entries"}
        </span>
      </div>

      {/* Content */}
      <div className="flex-1 overflow-auto p-3">
        {/* Create/Edit form */}
        {showCreate && (
          <div className="border border-slate-700 rounded-lg p-3 mb-3 bg-slate-900/50">
            <input
              type="text"
              value={formTitle}
              onChange={(e) => setFormTitle(e.target.value)}
              placeholder="Entry title..."
              className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500 mb-2"
            />
            <textarea
              value={formContent}
              onChange={(e) => setFormContent(e.target.value)}
              placeholder="Write your thoughts..."
              rows={4}
              className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500 resize-y mb-2"
            />
            <div className="flex items-center gap-2 mb-2">
              {ENTRY_TYPES.map((t) => (
                <button
                  key={t}
                  onClick={() => setFormType(t)}
                  className={`px-2 py-0.5 text-mini rounded ${
                    formType === t
                      ? "bg-indigo-600 text-white"
                      : "bg-slate-800 text-slate-400 hover:text-slate-300"
                  } cursor-pointer`}
                >
                  {t.charAt(0).toUpperCase() + t.slice(1)}
                </button>
              ))}
            </div>
            {runId && !editingEntry && (
              <label className="flex items-center gap-1 text-mini text-slate-400 mb-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={formSessionLevel}
                  onChange={(e) => setFormSessionLevel(e.target.checked)}
                  className="accent-indigo-500"
                />
                Session-level entry
              </label>
            )}
            <div className="flex gap-1.5 justify-end">
              <button
                onClick={resetForm}
                className="px-2 py-0.5 text-mini text-slate-400 hover:text-slate-200 cursor-pointer"
              >
                Cancel
              </button>
              <button
                onClick={editingEntry ? handleUpdate : handleCreate}
                className="px-2 py-0.5 text-mini bg-indigo-500 text-white rounded hover:bg-indigo-400 cursor-pointer"
              >
                {editingEntry ? "Update" : "Save"}
              </button>
            </div>
          </div>
        )}

        {/* Entry feed */}
        {filtered.length === 0 && !showCreate ? (
          <div className="flex flex-col items-center justify-center py-12 text-center">
            <p className="text-tiny text-slate-500 mb-3">
              No journal entries yet. Start documenting your research.
            </p>
            <button
              onClick={() => setShowCreate(true)}
              className="px-3 py-1 text-tiny bg-indigo-500 text-white rounded hover:bg-indigo-400 cursor-pointer"
            >
              New Entry
            </button>
          </div>
        ) : (
          filtered.map((entry) => (
            <JournalEntryCard
              key={entry.id}
              entry={entry}
              onEdit={handleEdit}
              onDelete={(id) => setDeleteConfirm(id)}
            />
          ))
        )}
      </div>

      {/* Delete confirmation */}
      <ConfirmDialog
        open={deleteConfirm !== null}
        title="Delete Journal Entry"
        message="Are you sure you want to delete this journal entry? This cannot be undone."
        confirmLabel="Delete"
        danger
        onConfirm={handleDelete}
        onCancel={() => setDeleteConfirm(null)}
      />
    </div>
  );
}
