import { useRef, useCallback, useState, type ReactNode, type MouseEvent as ReactMouseEvent } from "react";

interface Props {
  defaultHeight: number;
  minHeight?: number;
  maxHeight?: number;
  /**
   * X24: controlled collapse. When true the panel renders at height 0 and the
   * drag handle is hidden, so a sibling (e.g. the results zone) can take the
   * freed space. The last expanded height is remembered and restored when this
   * flips back to false — independent of the internal drag height.
   */
  collapsed?: boolean;
  children: ReactNode;
}

export default function ResizablePanel({
  defaultHeight,
  minHeight = 100,
  maxHeight = 800,
  collapsed = false,
  children,
}: Props) {
  const [height, setHeight] = useState(defaultHeight);
  const dragging = useRef(false);
  const startY = useRef(0);
  const startH = useRef(0);

  const onMouseDown = useCallback((e: ReactMouseEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragging.current = true;
    startY.current = e.clientY;
    startH.current = height;
    const onMouseMove = (ev: MouseEvent) => {
      if (!dragging.current) return;
      const delta = ev.clientY - startY.current;
      setHeight(Math.min(maxHeight, Math.max(minHeight, startH.current + delta)));
    };
    const onMouseUp = () => {
      dragging.current = false;
      document.removeEventListener("mousemove", onMouseMove);
      document.removeEventListener("mouseup", onMouseUp);
    };
    document.addEventListener("mousemove", onMouseMove);
    document.addEventListener("mouseup", onMouseUp);
  }, [height, minHeight, maxHeight]);

  return (
    <div style={{ height: collapsed ? 0 : height }} className="flex flex-col overflow-hidden">
      <div className="flex-1 min-h-0 overflow-hidden">{children}</div>
      {!collapsed && (
        <div
          onMouseDown={onMouseDown}
          className="h-1.5 bg-slate-800 hover:bg-indigo-500/50 cursor-row-resize flex-shrink-0 transition-colors"
          title="Drag to resize"
        />
      )}
    </div>
  );
}
