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

if (!page.includes("Promise.allSettled([getSettings(), getTargetLanguages()])")) {
  throw new Error("Workspace settings and language registry must settle before translation can start.");
}

const settleCallback = page.match(
  /Promise\.allSettled\(\[getSettings\(\), getTargetLanguages\(\)\]\)\.then\(\s*\([^)]*\) => \{([\s\S]*?)\n\s*\},\s*\n\s*\)/,
);
if (!settleCallback || settleCallback[1].includes("resetResultsForTarget")) {
  throw new Error("Late initialization callbacks must not reset or orphan an active job.");
}

if (
  !/if \(!initializationSettled(?: \|\| targetPreferenceSaving)?\)/.test(page) ||
  !sidebar.includes("!initializationSettled || running")
) {
  throw new Error("Start must stay disabled and guarded until initialization has settled.");
}

if (
  !/function handleFolderPathChange\([\s\S]*?setFolderPath\(path\);[\s\S]*?job\.resetResultsForTarget\(targetLanguage\);/.test(
    page,
  ) ||
  !page.includes("onFolderPathChange: handleFolderPathChange")
) {
  throw new Error("Changing chapters must clear pages, selection, diagnostics, and edit state.");
}

if (!/onClick=\{handlePickFolder\}[\s\S]*?disabled=\{running\}/.test(sidebar)) {
  throw new Error("The native folder picker must not change chapters while a job is running.");
}

if (!sidebar.includes("sidebar.rerender") || !sidebar.includes("regeneratePage")) {
  throw new Error("workspace sidebar must expose single-page regenerate");
}

console.log("workspace settings integration: ok");
