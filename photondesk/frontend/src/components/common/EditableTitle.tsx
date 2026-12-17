import { useState, useRef, useEffect } from "react";

interface Props {
  value: string;
  onSave: (newValue: string) => void;
  placeholder?: string;
  className?: string;
}

export default function EditableTitle({ value, onSave, placeholder = "Untitled", className = "" }: Props) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState(value);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editing && inputRef.current) {
      inputRef.current.select();
    }
  }, [editing]);

  // Sync external value changes when not editing
  useEffect(() => {
    if (!editing) setDraft(value);
  }, [value, editing]);

  const handleStartEdit = () => {
    setDraft(value);
    setEditing(true);
  };

  const handleSave = () => {
    setEditing(false);
    onSave(draft);
  };

  const handleCancel = () => {
    setEditing(false);
    setDraft(value);
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Enter") handleSave();
    if (e.key === "Escape") handleCancel();
  };

  if (editing) {
    return (
      <input
        ref={inputRef}
        value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onKeyDown={handleKeyDown}
        onBlur={handleSave}
        className={`bg-transparent border-b border-indigo-500 outline-none ${className}`}
      />
    );
  }

  return (
    <span
      onClick={handleStartEdit}
      className={`cursor-pointer hover:text-slate-100 ${className}`}
    >
      {value || placeholder}
    </span>
  );
}
