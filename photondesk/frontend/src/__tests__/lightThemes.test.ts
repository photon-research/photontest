import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, expect, it } from "vitest";

// Pale colours are made for the dark panels. On white and on paper each one that a component uses needs its own.
const css = readFileSync("src/index.css", "utf8");
const components = readdirSync("src/components", { recursive: true, encoding: "utf8" })
  .filter((name) => name.endsWith(".tsx") && !name.includes("__tests__"))
  .map((name) => readFileSync(join("src/components", name), "utf8")).join("\n");

describe("the Light and Paper themes", () => {
  it.each(["light", "paper"])("%s darkens every yellow text", (theme) => {
    const used = new Set(components.match(/(?<![\w:-])text-(amber|yellow)-[1-4]00/g));
    const rules = css.split("}").filter((rule) => rule.includes("color: #78350f") && rule.includes(`[data-theme="${theme}"]`) && !rule.includes("[data-live-page]")).join();
    // yellow-200 is the text of one badge that is dark in every theme.
    expect([...used].filter((name) => name !== "text-yellow-200" && !rules.includes(`.${name}`))).toEqual([]);
  });

  it("no tab stands on black: the page colour is the theme's own", () => {
    expect(css.split(".flexlayout__layout {")[1].split("}")[0]).toContain("--color-background: var(--color-slate-950)");
  });
});
