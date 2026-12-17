import { useEffect, useRef } from "react";

interface ChordMap {
  [key: string]: () => void;
}

interface ChordOptions {
  /** The leader key that starts a sequence (e.g. "g"). Matched case-insensitively. */
  leader: string;
  /** Follow-up keys -> actions, e.g. { r: openRecentRuns }. Matched case-insensitively. */
  chords: ChordMap;
  /** How long (ms) the leader stays "armed" before the sequence resets. Default 1500. */
  timeoutMs?: number;
  /** When false, the hook is inert (no chord ever fires). Default true. */
  enabled?: boolean;
}

/**
 * Leader-key chord sequences (vim / VS Code "g g" style). Pressing the bare
 * `leader` key "arms" the sequence; the next key is matched against `chords`
 * and, if found, fires that action. Any non-matching key (or a timeout, or a
 * modifier on the leader) cancels the pending sequence.
 *
 * Like {@link useKeyboardShortcuts}, sequences are ignored while the user is
 * typing in an input/textarea/contenteditable so they never steal keystrokes
 * from the editors. The leader must be pressed *without* Ctrl/Alt/Meta so it
 * can coexist with real `ctrl+x`-style shortcuts.
 */
export function useChordShortcuts({
  leader,
  chords,
  timeoutMs = 1500,
  enabled = true,
}: ChordOptions) {
  // Refs so the single listener always sees the latest config without
  // re-binding (and without resetting a pending sequence on every render).
  const chordsRef = useRef(chords);
  chordsRef.current = chords;
  const leaderRef = useRef(leader);
  leaderRef.current = leader;
  const timeoutMsRef = useRef(timeoutMs);
  timeoutMsRef.current = timeoutMs;

  useEffect(() => {
    if (!enabled) return;

    let armed = false;
    let timer: number | null = null;

    const disarm = () => {
      armed = false;
      if (timer !== null) {
        window.clearTimeout(timer);
        timer = null;
      }
    };

    const handler = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement)?.tagName;
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        (e.target as HTMLElement)?.isContentEditable
      ) {
        disarm();
        return;
      }

      const key = e.key.toLowerCase();

      if (armed) {
        // A modifier press alone (Shift/Ctrl/Alt/Meta) shouldn't break the
        // sequence; wait for the actual follow key.
        if (key === "shift" || key === "control" || key === "alt" || key === "meta") {
          return;
        }
        const action = chordsRef.current[key];
        disarm();
        if (action) {
          e.preventDefault();
          action();
        }
        return;
      }

      // Not yet armed: only a bare leader (no modifiers) arms the sequence.
      if (key === leaderRef.current.toLowerCase() && !e.ctrlKey && !e.altKey && !e.metaKey) {
        armed = true;
        timer = window.setTimeout(disarm, timeoutMsRef.current);
      }
    };

    window.addEventListener("keydown", handler);
    return () => {
      disarm();
      window.removeEventListener("keydown", handler);
    };
  }, [enabled]);
}
