import { useId, type ReactNode } from "react";

interface Props {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  /** Something is under way: a turning ring beside the message. */
  working?: boolean;
  danger?: boolean;
  /** Extra content under the message (e.g. a reason field). */
  children?: ReactNode;
  confirmDisabled?: boolean;
  /** Room for a list. */
  wide?: boolean;
  /** Text and buttons for reading a decision about money, also on a phone. */
  large?: boolean;
  /** Real money: a red frame. */
  red?: boolean;
  /** Without it the dialog only informs. */
  onConfirm?: () => void;
  onCancel: () => void;
}

export default function ConfirmDialog({
  open, title, message, confirmLabel = "Confirm", cancelLabel, working, danger, children, confirmDisabled, wide, large, red, onConfirm, onCancel,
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
        className={`bg-slate-800 border rounded-lg shadow-xl max-h-[90vh] overflow-y-auto ${red ? "border-red-500" : "border-slate-700"} ${large ? "p-5" : "p-4"} ${wide || large ? "w-[34rem] max-w-[95vw]" : "w-80"}`}
        onClick={(e) => e.stopPropagation()}
      >
        <h3 id={titleId} className={`${large ? "text-base" : "text-cozy"} font-semibold text-slate-200 mb-1`}>{title}</h3>
        <p id={descriptionId} className={large ? "mb-3 whitespace-pre-line text-reg text-slate-200 empty:hidden" : "text-mini text-slate-400 mb-4"}>{working && <span aria-hidden="true" className="mr-2 inline-block h-3.5 w-3.5 animate-spin rounded-full border-2 border-slate-500 border-t-indigo-400 align-[-2px]" />}{message}</p>
        {children}
        <div className="flex gap-2 justify-end">
          <button onClick={onCancel} className={`${large ? "min-h-10 px-4 text-reg" : "px-3 py-1 text-tiny"} text-slate-400 hover:text-slate-200 cursor-pointer`}>{cancelLabel ?? (onConfirm ? "Cancel" : "Close")}</button>
          {onConfirm && <button
            onClick={onConfirm}
            disabled={confirmDisabled}
            className={`${large ? "min-h-10 px-4 text-reg" : "px-3 py-1 text-tiny"} text-white rounded cursor-pointer disabled:opacity-50 disabled:cursor-default ${
              danger ? "bg-red-500 hover:bg-red-400" : "bg-indigo-500 hover:bg-indigo-400"
            }`}
          >{confirmLabel}</button>}
        </div>
      </div>
    </div>
  );
}
