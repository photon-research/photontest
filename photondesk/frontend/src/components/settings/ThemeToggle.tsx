import { Sun, Moon, ScrollText } from "lucide-react";
import { useThemeStore } from "@/stores/themeStore";

export default function ThemeToggle() {
  const theme = useThemeStore((s) => s.theme);
  const toggle = useThemeStore((s) => s.toggle);

  return (
    <div className="flex items-center justify-between">
      <span className="text-mini text-slate-300">Theme</span>
      <button
        role="button"
        onClick={toggle}
        className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-surface-2 border border-line-strong hover:border-slate-600 cursor-pointer text-mini"
      >
        <span className="text-slate-300">{theme === "dark" ? "Dark" : theme === "light" ? "Light" : "Paper"}</span>
        <span className="text-slate-500" aria-hidden="true">
          {theme === "dark" ? <Moon size={12} /> : theme === "light" ? <Sun size={12} /> : <ScrollText size={12} />}
        </span>
      </button>
    </div>
  );
}
