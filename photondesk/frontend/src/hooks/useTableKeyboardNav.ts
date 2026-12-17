import { useCallback, useEffect, useState } from "react";

/**
 * j/k/arrow + Enter keyboard navigation for a row-oriented table (sweep &
 * recent-runs tables). Owns an "active row" cursor:
 *
 *   j / ArrowDown -> next row
 *   k / ArrowUp   -> previous row
 *   Enter         -> activate the active row (caller decides what that means)
 *
 * Returns the active index (for `aria-selected`/scroll), a setter (so a mouse
 * hover/click can move the cursor), and a keydown handler to spread onto the
 * focusable grid container. The index is clamped whenever `count` shrinks.
 */
export function useTableKeyboardNav(
  count: number,
  onActivate: (index: number) => void,
) {
  const [activeIndex, setActiveIndex] = useState(0);

  useEffect(() => {
    setActiveIndex((i) => {
      if (count === 0) return 0;
      return Math.min(i, count - 1);
    });
  }, [count]);

  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent) => {
      if (count === 0) return;
      if (e.key === "j" || e.key === "ArrowDown") {
        e.preventDefault();
        setActiveIndex((i) => Math.min(i + 1, count - 1));
      } else if (e.key === "k" || e.key === "ArrowUp") {
        e.preventDefault();
        setActiveIndex((i) => Math.max(i - 1, 0));
      } else if (e.key === "Enter") {
        e.preventDefault();
        setActiveIndex((i) => {
          onActivate(i);
          return i;
        });
      }
    },
    [count, onActivate],
  );

  return { activeIndex, setActiveIndex, handleKeyDown };
}
