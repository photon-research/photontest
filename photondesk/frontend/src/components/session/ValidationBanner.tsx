import { X } from "lucide-react";

interface ValidationMessage {
  message: string;
}

interface Props {
  errors: ValidationMessage[];
  warnings: ValidationMessage[];
  onDismiss: () => void;
  onRevert?: () => void;
}

export default function ValidationBanner({ errors, warnings, onDismiss, onRevert }: Props) {
  if (errors.length === 0 && warnings.length === 0) return null;

  const hasErrors = errors.length > 0;
  const bgColor = hasErrors ? "bg-red-950/50 border-red-800" : "bg-amber-950/50 border-amber-800";
  const textColor = hasErrors ? "text-red-400" : "text-amber-400";
  const heading = hasErrors ? "Validation errors" : "Warnings";

  return (
    <div className={`px-3 py-2 border-b ${bgColor} flex items-start gap-2`}>
      <div className="flex-1 min-w-0">
        <div className={`text-tiny font-semibold ${textColor} mb-0.5`}>{heading}</div>
        <ul className="list-disc list-inside">
          {errors.map((e, i) => (
            <li key={`e-${i}`} className="text-mini text-red-400">{e.message}</li>
          ))}
          {warnings.map((w, i) => (
            <li key={`w-${i}`} className="text-mini text-amber-400">{w.message}</li>
          ))}
        </ul>
      </div>
      <div className="flex items-center gap-1.5 flex-shrink-0">
        {onRevert && (
          <button
            onClick={onRevert}
            className="px-2 py-0.5 text-mini font-medium rounded bg-amber-700 text-white hover:bg-amber-600 cursor-pointer"
          >
            Revert
          </button>
        )}
        <button
          onClick={onDismiss}
          aria-label="Dismiss"
          className={`inline-flex ${textColor} hover:text-slate-200 cursor-pointer`}
        >
          <X size={12} />
        </button>
      </div>
    </div>
  );
}
