import { useState, useCallback } from "react";
import { ChevronDown, ChevronRight, FileText } from "lucide-react";
import type { LibraryEntry } from "@/types/library";

interface Props {
  tree: LibraryEntry;
  onSelect: (entry: LibraryEntry) => void;
  onOpen: (entry: LibraryEntry) => void;
  selectedPath: string | null;
}

export default function LibraryTree({ tree, onSelect, onOpen, selectedPath }: Props) {
  return (
    <div className="text-tiny overflow-y-auto flex-1 min-h-0">
      {tree.children?.map((child) => (
        <TreeNode key={child.path || child.name} entry={child} depth={0} onSelect={onSelect} onOpen={onOpen} selectedPath={selectedPath} />
      ))}
    </div>
  );
}

function TreeNode({ entry, depth, onSelect, onOpen, selectedPath }: {
  entry: LibraryEntry;
  depth: number;
  onSelect: (e: LibraryEntry) => void;
  onOpen: (e: LibraryEntry) => void;
  selectedPath: string | null;
}) {
  const [expanded, setExpanded] = useState(false);
  const isDir = entry.type === "dir";
  const isSelected = entry.path === selectedPath;
  const handleClick = useCallback(() => {
    if (isDir) {
      setExpanded((v) => !v);
    } else {
      onSelect(entry);
    }
  }, [isDir, entry, onSelect]);
  const handleDoubleClick = useCallback(() => {
    if (!isDir) onOpen(entry);
  }, [isDir, entry, onOpen]);
  const indent = depth * 12 + 4;
  return (
    <>
      {/* A real button: Tab reaches it, Space selects a file or opens a folder,
          Enter opens a file (as a double-click does). */}
      <button
        type="button"
        data-library-path={entry.path}
        onClick={handleClick}
        onDoubleClick={handleDoubleClick}
        onKeyDown={(e) => {
          if (e.key !== "Enter" || isDir) return;
          e.preventDefault();
          onSelect(entry);
          onOpen(entry);
        }}
        aria-expanded={isDir ? expanded : undefined}
        aria-current={isSelected ? "true" : undefined}
        style={{ paddingLeft: indent }}
        className={`flex w-full text-left items-center gap-1.5 py-1 px-1 cursor-pointer rounded-sm transition-colors ${
          isSelected ? "bg-indigo-500/20 text-slate-100" : "text-slate-300 hover:bg-slate-800"
        }`}
      >
        {isDir ? (
          <span className="text-slate-500 w-3 inline-flex justify-center" aria-hidden="true">{expanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}</span>
        ) : (
          <span className="text-slate-500 w-3 inline-flex justify-center" aria-hidden="true"><FileText size={11} /></span>
        )}
        <span className="truncate flex-1">{entry.title || entry.name}</span>
        {!isDir && entry.strategy_count != null && entry.strategy_count > 1 && (
          <span className="bg-indigo-500/30 text-indigo-300 text-micro px-1 rounded">{entry.strategy_count}</span>
        )}
      </button>
      {isDir && expanded && entry.children?.map((child) => (
        <TreeNode key={child.path || child.name} entry={child} depth={depth + 1} onSelect={onSelect} onOpen={onOpen} selectedPath={selectedPath} />
      ))}
    </>
  );
}
