import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const hook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const views = readFileSync(new URL("../components/views.ts", import.meta.url), "utf8");
const stageWorkbench = readFileSync(new URL("../components/stage-workbench.tsx", import.meta.url), "utf8");

if (!apiClient.includes("export type PageArtifacts")) {
  throw new Error("api-client must export PageArtifacts.");
}

if (!apiClient.includes("page_id?: string | null")) {
  throw new Error("PageResult must include optional page_id.");
}

if (!apiClient.includes("export async function getPageArtifacts")) {
  throw new Error("api-client must expose getPageArtifacts.");
}

if (!apiClient.includes("/api/pages/artifacts?")) {
  throw new Error("getPageArtifacts must call backend page artifacts endpoint.");
}

if (!hook.includes('event.type === "page_started"') || !hook.includes("const eventPageId = event.page_id ?? null")) {
  throw new Error("translation job hook must capture page_id on page_started.");
}

if (!hook.includes('event.type === "page_done"') || !hook.includes("page_id: eventPageId ?? (idx >= 0 ? current[idx].page_id ?? null : null)")) {
  throw new Error("translation job hook must preserve page_id on page_done.");
}

if (!views.includes('"ocr"') || !views.includes('"inpaint"') || !views.includes('"translate"')) {
  throw new Error("view registry must keep stage workbench tabs wired.");
}

if (!page.includes("renderView(view, workspaceProps)") || !page.includes('view === "workspace"')) {
  throw new Error("app page must keep stage workbench render wiring in place.");
}

if (!stageWorkbench.includes("export function StageWorkbench")) {
  throw new Error("stage-workbench component must export StageWorkbench.");
}

if (!stageWorkbench.includes("getPageArtifacts({")) {
  throw new Error("stage-workbench must load page artifacts via getPageArtifacts.");
}
