import { useState, useRef, useEffect } from "react";
import { useAnnotationStore } from "@/stores/annotationStore";
import type { TradeAnnotation } from "@/types/annotation";

interface Props {
  sessionId: string;
  runId: string;
  tradeIndex: number;
  annotation: TradeAnnotation | null;
  onClose: () => void;
}

export default function TradeAnnotationPopover({
  sessionId, runId, tradeIndex, annotation, onClose,
}: Props) {
  const [content, setContent] = useState(annotation?.content ?? "");
  const [tags, setTags] = useState<string[]>(annotation?.tags ?? []);
  const [tagInput, setTagInput] = useState("");
  const { saveAnnotation, deleteAnnotation } = useAnnotationStore();
  const popoverRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        onClose();
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [onClose]);

  const handleSave = async () => {
    await saveAnnotation(sessionId, runId, tradeIndex, { content, tags });
    onClose();
  };

  const handleDelete = async () => {
    await deleteAnnotation(sessionId, runId, tradeIndex);
    onClose();
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      onClose();
    }
  };

  const handleTagKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === "Enter" && tagInput.trim()) {
      e.preventDefault();
      if (!tags.includes(tagInput.trim())) {
        setTags([...tags, tagInput.trim()]);
      }
      setTagInput("");
    }
  };

  const removeTag = (tag: string) => {
    setTags(tags.filter((t) => t !== tag));
  };

  return (
    <div
      ref={popoverRef}
      className="absolute z-50 bg-slate-900 border border-slate-700 rounded-lg shadow-xl p-3 w-[300px]"
      onKeyDown={handleKeyDown}
    >
      <textarea
        value={content}
        onChange={(e) => setContent(e.target.value)}
        placeholder="Add annotation..."
        rows={3}
        className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500 resize-y"
        autoFocus
      />
      {/* Tags */}
      <div className="mt-2">
        <div className="flex flex-wrap gap-1 mb-1">
          {tags.map((tag) => (
            <span
              key={tag}
              className="px-1.5 py-0 rounded-full bg-indigo-500/20 text-micro text-indigo-300 flex items-center gap-0.5"
            >
              {tag}
              <button onClick={() => removeTag(tag)} className="text-indigo-400 hover:text-white cursor-pointer">&times;</button>
            </span>
          ))}
        </div>
        <input
          type="text"
          value={tagInput}
          onChange={(e) => setTagInput(e.target.value)}
          onKeyDown={handleTagKeyDown}
          placeholder="Add tag (Enter)"
          className="w-full bg-slate-800 border border-slate-700 rounded px-2 py-0.5 text-mini text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500"
        />
      </div>
      {/* Actions */}
      <div className="flex items-center justify-between mt-2">
        <div>
          {annotation && (
            <button
              onClick={handleDelete}
              className="text-mini text-red-400 hover:text-red-300 cursor-pointer"
            >
              Delete
            </button>
          )}
        </div>
        <div className="flex gap-1.5">
          <button
            onClick={onClose}
            className="px-2 py-0.5 text-mini text-slate-400 hover:text-slate-200 cursor-pointer"
          >
            Cancel
          </button>
          <button
            onClick={handleSave}
            className="px-2 py-0.5 text-mini bg-indigo-500 text-white rounded hover:bg-indigo-400 cursor-pointer"
          >
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
