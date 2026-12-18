import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import "./index.css";
import { registerSW } from "virtual:pwa-register";

// A newly installed backend and its hashed frontend assets become one unit:
// activate the new worker and reload the page instead of leaving an old UI
// talking to a new schema until the next manual restart.
const updateSW = registerSW({
  immediate: true,
  onNeedRefresh() {
    void updateSW(true);
  },
});

// Apply initial theme + density before first render to avoid a flash/reflow.
// Theme: explicit stored pref wins; otherwise honor the OS prefers-color-scheme.
const storedTheme = (() => {
  try {
    return localStorage.getItem("photondesk-theme");
  } catch {
    return null;
  }
})();
const osDark =
  typeof matchMedia === "function" &&
  matchMedia("(prefers-color-scheme: dark)").matches;
const theme =
  storedTheme === "light" || storedTheme === "dark" || storedTheme === "paper"
    ? storedTheme
    : osDark
      ? "dark"
      : "light";
document.documentElement.setAttribute("data-theme", theme);

// Density: persisted by the settings store under photondesk-settings.
const density = (() => {
  try {
    const raw = localStorage.getItem("photondesk-settings");
    if (raw) {
      const parsed = JSON.parse(raw);
      const d = parsed?.state?.density;
      if (d === "compact" || d === "comfortable") return d;
    }
  } catch {
    // ignore
  }
  return "comfortable";
})();
document.documentElement.setAttribute("data-density", density);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>
);
