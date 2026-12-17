import { useId, type ReactNode } from "react";

interface Props {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  danger?: boolean;
  /** Extra content under the message (e.g. a reason field). */
  children?: ReactNode;
  confirmDisabled?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

export default function ConfirmDialog({
  open, title, message, confirmLabel = "Confirm", danger, children, confirmDisabled, onConfirm, onCancel,
}: Props) {
  const titleId = useId();
  const descriptionId = useId();
  if (!open) return null;

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onCancel}>
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        aria-describedby={descriptionId}
        className="bg-slate-800 border border-slate-700 rounded-lg p-4 w-80 shadow-xl"
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id={titleId} className="text-cozy font-semibold text-slate-200 mb-1">{title}</h3>
        <p id={descriptionId} className="text-mini text-slate-400 mb-4">{message}</p>
        {children}
        <div className="flex gap-2 justify-end">
          <button onClick={onCancel} className="px-3 py-1 text-tiny text-slate-400 hover:text-slate-200 cursor-pointer">Cancel</button>
          <button
            onClick={onConfirm}
            disabled={confirmDisabled}
            className={`px-3 py-1 text-tiny text-white rounded cursor-pointer disabled:opacity-50 disabled:cursor-default ${
              danger ? "bg-red-500 hover:bg-red-400" : "bg-indigo-500 hover:bg-indigo-400"
            }`}
          >{confirmLabel}</button>
        </div>
      </div>
    </div>
  );
}
