import { readFileSync } from "node:fs";

const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");

if (!page.includes("getSettings")) {
  throw new Error("Main workspace must load persisted settings.");
}

if (!page.includes("default_provider") || !page.includes("default_style")) {
  throw new Error("Main workspace must apply default provider/style from settings.");
}

if (!page.includes("default_model")) {
  throw new Error("Main workspace must expose the active provider model from settings.");
}

if (!sidebar.includes("modelName")) {
  throw new Error("Workspace sidebar must display the active provider model.");
}

if (!sidebar.includes("folderPath") || !sidebar.includes("onFolderPathChange")) {
  throw new Error("Workspace sidebar must allow folder path editing when native dialog is unavailable.");
}
