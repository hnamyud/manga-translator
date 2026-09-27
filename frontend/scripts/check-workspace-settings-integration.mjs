import { readFileSync } from "node:fs";

const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");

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

if (!sidebar.includes("folderPath") || !sidebar.includes('onFolderPathChange("")')) {
  throw new Error("Workspace sidebar must return to the Project Library for folder switching.");
}

if (!page.includes("await getSettings(true)") || !page.includes("await getTargetLanguages()") || !page.includes("ready: false")) {
  throw new Error("Provider settings must load early while translation waits for real font support.");
}
if (!page.includes("if (cancelled) return;") || !page.includes("if (targetUnavailable)")) {
  throw new Error("Late language loading must not orphan a job or enable unsupported translation.");
}

if (
  !/if \(!initializationSettled(?: \|\| targetPreferenceSaving)?\)/.test(page) ||
  !sidebar.includes("!initializationSettled || running")
) {
  throw new Error("Start must stay disabled and guarded until initialization has settled.");
}

if (
  !page.includes('changeView("projects")') ||
  !page.includes("job.resetResultsForTarget(targetLanguage)") ||
  !page.includes("onFolderPathChange: handleFolderPathChange")
) {
  throw new Error("Changing chapters must clear pages, selection, diagnostics, and edit state.");
}

if (!sidebar.includes('onClick={() => onFolderPathChange("")}') || !sidebar.includes("disabled={running}")) {
  throw new Error("Project switching must be blocked while a job is running.");
}

if (!apiClient.includes('"/api/system/pick-folder"') || !apiClient.includes('"X-Manga-UI": "1"')) {
  throw new Error("The folder picker must call the local backend with the UI-only header.");
}

if (!sidebar.includes("sidebar.rerender") || !sidebar.includes("regeneratePage")) {
  throw new Error("workspace sidebar must expose single-page regenerate");
}

console.log("workspace settings integration: ok");
