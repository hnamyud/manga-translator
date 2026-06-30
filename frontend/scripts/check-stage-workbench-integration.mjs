import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const hook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const views = readFileSync(new URL("../components/views.ts", import.meta.url), "utf8");
const stageWorkbench = readFileSync(new URL("../components/stage-workbench.tsx", import.meta.url), "utf8");
const ocrWorkbench = readFileSync(new URL("../components/ocr-workbench.tsx", import.meta.url), "utf8");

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

if (!/event\.type === "page_started"[\s\S]*event\.page_id/.test(hook)) {
  throw new Error("translation job hook must capture page_id on page_started.");
}

if (!/event\.type === "page_done"[\s\S]*page_id:\s*eventPageId[\s\S]*current\[idx\]\.page_id/.test(hook)) {
  throw new Error("translation job hook must preserve page_id on page_done.");
}

if (!views.includes('"ocr"') || !views.includes('"inpaint"') || !views.includes('"translate"')) {
  throw new Error("view registry must keep stage workbench tabs wired.");
}

if (!/renderView\(view, workspaceProps\)/.test(page) || !/view === "workspace"/.test(page)) {
  throw new Error("app page must keep stage workbench render wiring in place.");
}

if (!stageWorkbench.includes("export function StageWorkbench")) {
  throw new Error("stage-workbench component must export StageWorkbench.");
}

if (!/getPageArtifacts\(/.test(stageWorkbench)) {
  throw new Error("stage-workbench must load page artifacts via getPageArtifacts.");
}

if (!/export function OcrWorkbench/.test(ocrWorkbench)) {
  throw new Error("ocr-workbench component must export OcrWorkbench.");
}

if (!ocrWorkbench.includes("metadata_path")) {
  throw new Error("ocr-workbench must reference metadata_path.");
}

if (!/detect_debug_path|mask_debug_path|source_image_path/.test(ocrWorkbench)) {
  throw new Error("ocr-workbench must reference OCR preview artifact paths.");
}
