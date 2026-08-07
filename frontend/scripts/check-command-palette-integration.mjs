import { readFileSync } from "node:fs";

const palette = readFileSync(new URL("../components/command-palette.tsx", import.meta.url), "utf8");
const shell = readFileSync(new URL("../components/app-shell.tsx", import.meta.url), "utf8");

if (!palette.includes("CommandPalette") || !palette.includes("export function CommandPalette")) {
  throw new Error("missing CommandPalette component");
}
if (!shell.includes("CommandPalette")) {
  throw new Error("shell must render CommandPalette");
}
if (!shell.includes('key.toLowerCase() === "k"') && !shell.includes("key.toLowerCase() === 'k'")) {
  throw new Error("shell must open palette on Ctrl/Cmd+K");
}
if (!shell.includes("command.openWorkspace") || !shell.includes("command.toggleFocus")) {
  throw new Error("palette items must include view and focus commands");
}

console.log("command palette integration: ok");
