import { useState, useRef, useEffect } from "react";
import { StickyNote } from "lucide-react";
import { useClickOutside } from "@/hooks/useClickOutside";

interface Props {
  notes: string;
  onChange: (notes: string) => void;
  label?: string;
  placeholder?: string;
}

// Portfolio notes live in a header popover (Phase 3: results first), so they no
// longer push the editor and results down. The button shows the first line.
export default function SessionNotesField({ notes, onChange, label = "Notes", placeholder = "Add portfolio notes..." }: Props) {
  const [open, setOpen] = useState(false);
  const [localValue, setLocalValue] = useState(notes);
  const rootRef = useRef<HTMLDivElement>(null);
  const buttonRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    setLocalValue(notes);
  }, [notes]);

  const save = () => {
    if (localValue !== notes) onChange(localValue);
  };

  useClickOutside(rootRef, () => {
    if (!open) return;
    save();
    setOpen(false);
  });

  const firstLine = notes.split("\n")[0].trim();

  return (
    <div ref={rootRef} className="relative min-w-0">
      <button
        ref={buttonRef}
        type="button"
        onClick={() => {
          if (open) save();
          setOpen((v) => !v);
        }}
        aria-expanded={open}
        title={notes || "Add notes"}
        className="flex max-w-[420px] items-center gap-1 rounded px-1.5 py-0.5 text-mini text-slate-500 hover:bg-slate-800 hover:text-slate-300 cursor-pointer"
      >
        <StickyNote size={11} aria-hidden="true" className="flex-shrink-0" />
        <span className="flex-shrink-0">{label}</span>
        {firstLine && <span className="truncate text-slate-400">· {firstLine}</span>}
      </button>
      {open && (
        <div className="absolute left-0 top-full z-40 mt-1 w-[520px] max-w-[80vw] rounded border border-slate-700 bg-slate-900 p-2 shadow-xl">
          <textarea
            autoFocus
            value={localValue}
            onChange={(e) => setLocalValue(e.target.value)}
            onBlur={save}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                // Leaving the text saves it, once.
                buttonRef.current?.focus();
                setOpen(false);
              }
            }}
            placeholder={placeholder}
            rows={5}
            className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-tiny text-slate-300 placeholder-slate-500 outline-none focus:border-indigo-500 resize-y"
          />
        </div>
      )}
    </div>
  );
}
