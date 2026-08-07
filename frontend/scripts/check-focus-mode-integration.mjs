import { readFileSync } from "node:fs";

const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const shell = readFileSync(new URL("../components/app-shell.tsx", import.meta.url), "utf8");
const topBar = readFileSync(new URL("../components/top-app-bar.tsx", import.meta.url), "utf8");

if (!sidebar.includes("imageUrl(") || !sidebar.includes("size-8")) {
  throw new Error("workspace sidebar must show page thumbnails via imageUrl");
}

if (!shell.includes("focusMode")) throw new Error("app-shell must support focusMode");
if (!topBar.includes("app.focus")) throw new Error("top bar must localize the focus toggle");
if (!shell.includes('event.key === "f"') && !shell.includes('event.key === "F"')) {
  throw new Error("focus mode must toggle on F");
}

console.log("focus mode integration: ok");
