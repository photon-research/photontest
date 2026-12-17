// frontend/src/constants/navChords.ts
//
// L7: leader-key chord (vim / VS Code "g g" style) navigation scheme.
//
// A single source of truth shared by AppShell (which binds the actions) and
// the KeyboardCheatsheet (which displays them). Chords are NOT in the
// rebindable shortcutStore: they are multi-key sequences, not single combos,
// so they are presented statically alongside the other hardcoded helpers
// (Shift+? cheatsheet, Ctrl+B sidebar).

/** The leader key that opens a navigation chord. Pressed bare (no modifiers). */
export const NAV_LEADER = "g";

export interface NavChord {
  /** The follow-up key after the leader (lowercase, single char). */
  key: string;
  /** Human label for the cheatsheet. */
  label: string;
}

/**
 * Letter chords under the nav leader. Digit chords (`g 1` … `g 9`,
 * jump-to-tab-N) are generated separately since they are parameterised.
 */
export const NAV_CHORDS: NavChord[] = [
  { key: "r", label: "Recent Runs" },
  { key: "d", label: "Data Explorer" },
  { key: "t", label: "Template Gallery" },
  { key: "h", label: "Help / Getting Started" },
];

/** How many tabs the digit chords can jump to (g 1 … g 9). */
export const NAV_TAB_DIGITS = 9;

/** "g then <key>" formatted for the cheatsheet, e.g. "G then R". */
export function formatChord(key: string): string {
  return `${NAV_LEADER.toUpperCase()} then ${key.toUpperCase()}`;
}
