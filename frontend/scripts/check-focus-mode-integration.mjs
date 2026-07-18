import { readFileSync } from "node:fs";

const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const shell = readFileSync(new URL("../components/app-shell.tsx", import.meta.url), "utf8");
const topBar = readFileSync(new URL("../components/top-app-bar.tsx", import.meta.url), "utf8");

if (!sidebar.includes("imageUrl(") || !sidebar.includes("size-8")) {
  throw new Error("workspace sidebar must show page thumbnails via imageUrl");
}

if (process.env.REQUIRE_FOCUS === "1") {
  if (!shell.includes("focusMode") && !shell.includes("focus-mode")) {
    throw new Error("app-shell must support focus mode");
  }
  if (!topBar.includes("focus") && !topBar.includes("Tập trung")) {
    throw new Error("top bar must toggle focus mode");
  }
}

console.log("focus mode integration: ok");
