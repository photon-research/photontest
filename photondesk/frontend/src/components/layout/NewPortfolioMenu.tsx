import { useEffect, useRef } from "react";
import { useClickOutside } from "@/hooks/useClickOutside";
import { TEMPLATE_CATALOG } from "@/templates/catalog";
import { NEW_RTS_EVENT } from "@/templates/rtsTemplate";
import type { BuiltInTemplate } from "@/templates/types";

interface Props {
  open: boolean;
  onClose: () => void;
  onCreateBlank: () => void;
  onDuplicateCurrent: () => void;
  onCreateFromTemplate?: (templateId: string) => void;
  duplicateDisabled?: boolean;
}

export default function NewPortfolioMenu({
  open,
  onClose,
  onCreateBlank,
  onDuplicateCurrent,
  onCreateFromTemplate,
  duplicateDisabled = false,
}: Props) {
  const ref = useRef<HTMLDivElement>(null);
  useClickOutside(ref, onClose);
  useEffect(() => {
    if (!open) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [open, onClose]);
  if (!open) {
    return null;
  }
  return (
    <div
      ref={ref}
      className="rounded-xl border border-slate-700 bg-slate-900/95 p-2 shadow-xl shadow-slate-950/50"
    >
      <div className="mb-1 px-1 text-mini font-semibold uppercase tracking-wider text-slate-500">
        Create
      </div>
      <div className="flex flex-col gap-1">
        <button
          type="button"
          onClick={() => {
            window.dispatchEvent(new CustomEvent(NEW_RTS_EVENT));
            onClose();
          }}
          className="rounded px-2 py-1.5 text-left text-tiny text-slate-200 hover:bg-slate-800 cursor-pointer"
        >
          <span>RTS Script</span>
          <span className="ml-1.5 text-micro font-semibold uppercase tracking-wide text-indigo-400 border border-indigo-500/40 rounded px-1 leading-4">
            recommended
          </span>
        </button>
        <button
          type="button"
          onClick={onCreateBlank}
          className="rounded px-2 py-1.5 text-left text-tiny text-slate-200 hover:bg-slate-800 cursor-pointer"
        >
          Blank PTS Script
        </button>
        <button
          type="button"
          onClick={() => {
            window.dispatchEvent(new CustomEvent("photondesk:open-template-gallery"));
            onClose();
          }}
          className="rounded px-2 py-1.5 text-left text-tiny text-slate-200 hover:bg-slate-800 cursor-pointer"
        >
          Browse Templates
        </button>
        <button
          type="button"
          onClick={() => {
            window.dispatchEvent(new CustomEvent("photondesk:switch-sidebar", { detail: { mode: "library" } }));
            onClose();
          }}
          className="rounded px-2 py-1.5 text-left text-tiny text-slate-200 hover:bg-slate-800 cursor-pointer"
        >
          Browse Library
        </button>
        <button
          type="button"
          disabled={duplicateDisabled}
          onClick={onDuplicateCurrent}
          className="rounded px-2 py-1.5 text-left text-tiny text-slate-200 hover:bg-slate-800 cursor-pointer disabled:cursor-not-allowed disabled:text-slate-500 disabled:hover:bg-transparent"
        >
          Duplicate Current
        </button>
      </div>
      {onCreateFromTemplate && TEMPLATE_CATALOG.length > 0 && (
        <>
          <div className="my-1.5 border-t border-slate-700" />
          <div className="mb-1 px-1 text-mini font-semibold uppercase tracking-wider text-slate-500">
            Templates
          </div>
          <div className="flex flex-col gap-1">
            {TEMPLATE_CATALOG.map((template: BuiltInTemplate) => (
              <button
                key={template.id}
                type="button"
                onClick={() => {
                  onCreateFromTemplate(template.id);
                  onClose();
                }}
                className="rounded px-2 py-1.5 text-left hover:bg-slate-800 cursor-pointer"
              >
                <div className="flex items-center gap-1.5">
                  <span className="text-tiny text-slate-200">{template.title}</span>
                  {template.recommended && (
                    <span className="text-micro font-semibold uppercase tracking-wide text-indigo-400 border border-indigo-500/40 rounded px-1 leading-4">
                      recommended
                    </span>
                  )}
                  {template.complexity && template.complexity !== "starter" && (
                    <span className="text-micro text-slate-500 capitalize">{template.complexity}</span>
                  )}
                </div>
                {template.description && (
                  <div className="text-mini text-slate-500 mt-0.5 leading-snug">{template.description}</div>
                )}
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
