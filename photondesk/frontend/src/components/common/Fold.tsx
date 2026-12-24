// A section that is read only when opened. `open` from a link also brings it into view.

import { useEffect, useRef, useState, type ReactNode } from "react";

interface Props {
  title: string;
  /** What is inside, beside the title. */
  about: string;
  open?: boolean;
  testId?: string;
  children: ReactNode;
}

export default function Fold({ title, about, open: linked = false, testId, children }: Props) {
  const [open, setOpen] = useState(linked);
  const ref = useRef<HTMLDetailsElement>(null);
  useEffect(() => { if (linked) ref.current?.scrollIntoView?.({ block: "start" }); }, [linked]);
  return (
    <details ref={ref} open={open} onToggle={(e) => setOpen(e.currentTarget.open)} className="border-t border-slate-800" data-testid={testId}>
      <summary className="cursor-pointer px-3 py-2 text-tiny font-medium text-slate-300">
        {title} <span className="font-normal text-slate-500">{about}</span>
      </summary>
      {open && children}
    </details>
  );
}
