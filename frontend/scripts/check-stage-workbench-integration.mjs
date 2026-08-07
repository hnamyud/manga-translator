import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const hook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const stageWorkbench = readFileSync(new URL("../components/stage-workbench.tsx", import.meta.url), "utf8");
const ocrWorkbench = readFileSync(new URL("../components/ocr-workbench.tsx", import.meta.url), "utf8");
const inpaintWorkbench = readFileSync(new URL("../components/inpaint-workbench.tsx", import.meta.url), "utf8");
const translateWorkbench = readFileSync(new URL("../components/translate-workbench.tsx", import.meta.url), "utf8");

if (!apiClient.includes("export type PageArtifacts")) {
  throw new Error("api-client must export PageArtifacts.");
}

if (!apiClient.includes("page_id?: string | null")) {
  throw new Error("PageResult must include optional page_id.");
}

if (!apiClient.includes("export async function getPageArtifacts")) {
  throw new Error("api-client must expose getPageArtifacts.");
}

if (!apiClient.includes("export type Region")) {
  throw new Error("api-client must export Region metadata type.");
}

if (!apiClient.includes("export type PageMetadata")) {
  throw new Error("api-client must export PageMetadata metadata type.");
}

if (!apiClient.includes("export async function getPageMetadata")) {
  throw new Error("api-client must expose getPageMetadata.");
}

if (!apiClient.includes("export async function savePageMetadata")) {
  throw new Error("api-client must expose savePageMetadata.");
}

if (!apiClient.includes("export async function regeneratePage")) {
  throw new Error("api-client must expose regeneratePage.");
}

if (!apiClient.includes("/api/pages/artifacts?")) {
  throw new Error("getPageArtifacts must call backend page artifacts endpoint.");
}

if (!apiClient.includes("/api/pages/metadata?")) {
  throw new Error("getPageMetadata must call backend page metadata endpoint.");
}

if (!apiClient.includes("/api/pages/regenerate")) {
  throw new Error("regeneratePage must call backend page regenerate endpoint.");
}

if (!/event\.type === "page_started"[\s\S]*event\.page_id/.test(hook)) {
  throw new Error("translation job hook must capture page_id on page_started.");
}

if (!/event\.type === "page_done"[\s\S]*page_id:\s*eventPageId[\s\S]*current\[idx\]\.page_id/.test(hook)) {
  throw new Error("translation job hook must preserve page_id on page_done.");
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

if (!ocrWorkbench.includes("usePageMetadataEditor")) {
  throw new Error("ocr-workbench must use the metadata-backed editor.");
}

if (!ocrWorkbench.includes("onStartOcr") || !ocrWorkbench.includes('t("ocr.run")')) {
  throw new Error("ocr-workbench must expose the chapter Phase A action.");
}

if (ocrWorkbench.includes("regeneratePage")) {
  throw new Error("ocr-workbench must not call Phase B regenerate.");
}

const regionEditor = readFileSync(new URL("../components/region-fields-editor.tsx", import.meta.url), "utf8");

if (!ocrWorkbench.includes('"ocr.manualTranslation"') || !(ocrWorkbench.includes("RegionFieldsEditor") && regionEditor.includes("source_text") && regionEditor.includes('t("regionEditor.advanced")'))) {
  throw new Error("ocr-workbench must expose source text, manual translation, and advanced geometry editors (via RegionFieldsEditor).");
}

if (!ocrWorkbench.includes("jsonErrors") || !ocrWorkbench.includes("hasJsonErrors")) {
  throw new Error("ocr-workbench must track invalid JSON editor state.");
}

if (!ocrWorkbench.includes("editor.hasJsonErrors")) {
  throw new Error("ocr-workbench must block saving while JSON fields are invalid.");
}

if (!ocrWorkbench.includes('buildPreviewOptions') || !stageWorkbench.includes("detect_debug_path") || !stageWorkbench.includes("mask_debug_path") || !stageWorkbench.includes("source_image_path")) {
  throw new Error("ocr-workbench must reference OCR preview artifact paths (via buildPreviewOptions).");
}

if (!/export function InpaintWorkbench/.test(inpaintWorkbench)) {
  throw new Error("inpaint-workbench component must export InpaintWorkbench.");
}

if (!stageWorkbench.includes("clean_image_path")) {
  throw new Error("preview builder must reference clean_image_path.");
}

if (!/export function TranslateWorkbench/.test(translateWorkbench)) {
  throw new Error("translate-workbench component must export TranslateWorkbench.");
}

if (!translateWorkbench.includes("bubbles")) {
  throw new Error("translate-workbench must reference bubbles.");
}

if (!page.includes('"ocr" <') && !/view === "ocr"[\s\S]*<OcrWorkbench/.test(page)) {
  throw new Error("app page must render OcrWorkbench for the OCR view.");
}

if (!/view === "inpaint"[\s\S]*<InpaintWorkbench/.test(page)) {
  throw new Error("app page must render InpaintWorkbench for the inpaint view.");
}

if (!/view === "translate"[\s\S]*<TranslateWorkbench/.test(page)) {
  throw new Error("app page must render TranslateWorkbench for the translate view.");
}

if (!hook.includes("terminalEventSeenRef")) {
  throw new Error("translation job hook must not report backend disconnect after terminal events.");
}
