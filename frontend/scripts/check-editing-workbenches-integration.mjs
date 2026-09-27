import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const hook = readFileSync(new URL("../hooks/use-page-metadata-editor.ts", import.meta.url), "utf8");
const jobHook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const stageWorkbench = readFileSync(new URL("../components/stage-workbench.tsx", import.meta.url), "utf8");
const inpaint = readFileSync(new URL("../components/inpaint-workbench.tsx", import.meta.url), "utf8");
const ocr = readFileSync(new URL("../components/ocr-workbench.tsx", import.meta.url), "utf8");
const library = readFileSync(new URL("../components/project-library.tsx", import.meta.url), "utf8");
const translate = readFileSync(new URL("../components/translate-workbench.tsx", import.meta.url), "utf8");
const previewTabs = readFileSync(new URL("../components/ui/preview-tabs.tsx", import.meta.url), "utf8");
const compareCanvas = readFileSync(new URL("../components/compare-canvas.tsx", import.meta.url), "utf8");
const artworkVisibility = readFileSync(new URL("../lib/artwork-visibility.ts", import.meta.url), "utf8");
const regionEditor = readFileSync(new URL("../components/region-fields-editor.tsx", import.meta.url), "utf8");

if (!library.includes("await pickMangaFolder(path)") || !ocr.includes('onFolderPathChange("")') || ocr.includes("@tauri-apps/plugin-dialog")) {
  throw new Error("Project Library must own folder picking and OCR must return there to switch project.");
}

if (!apiClient.includes("translations?: Record<string, string>")) {
  throw new Error("Region type must expose translations map.");
}

if (!hook.includes("export function usePageMetadataEditor")) {
  throw new Error("Shared metadata editor hook must exist.");
}

if (!hook.includes("savePageMetadata") || !hook.includes("regeneratePage") || !hook.includes("getPageMetadata")) {
  throw new Error("Metadata editor hook must load, save, and regenerate metadata.");
}

if (!hook.includes("updateRegionTranslation")) {
  throw new Error("Metadata editor hook must update translation values.");
}

if (!jobHook.includes("function updatePageBubbles")) {
  throw new Error("Translation job hook must expose page bubble updates.");
}

if (!stageWorkbench.includes("pages?: PageResult[]") || !stageWorkbench.includes("onSelectPage")) {
  throw new Error("StageWorkbench must support page selection.");
}

if (!page.includes("onPageBubblesChange: job.updatePageBubbles")) {
  throw new Error("App page must wire bubble update callback.");
}

if (!page.includes("job.jobId !== null")) {
  throw new Error("Automatic Phase A hydration must not overwrite a completed A+B job projection.");
}

if (!jobHook.includes('(event.job_kind ?? jobKind) === "ocr"')) {
  throw new Error("Terminal Phase A hydration must be restricted to OCR jobs.");
}

if (!/<OcrWorkbench[\s\S]*?onPageBubblesChange=\{workspaceProps\.onPageBubblesChange\}[\s\S]*?\/>/.test(page)) {
  throw new Error("App page must wire OCR re-detect results into shared page state.");
}

if (!inpaint.includes("usePageMetadataEditor") || !inpaint.includes("RegionFieldsEditor")) {
  throw new Error("Inpaint workbench must use metadata-backed region editor.");
}

if (!inpaint.includes('t("inpaint.regenerate")') || !(inpaint.includes("mask_debug_path") || (inpaint.includes("buildPreviewOptions") && stageWorkbench.includes("mask_debug_path")))) {
  throw new Error("Inpaint workbench must regenerate and preview mask artifacts.");
}

if (!apiClient.includes("startOcrJob") || !apiClient.includes("getPhaseAChapter")) {
  throw new Error("API client must expose Phase A job and hydration endpoints.");
}

if (!apiClient.includes("ApiError")) {
  throw new Error("API client must expose structured API failures for rerun confirmation.");
}

if (!ocr.includes('t("ocr.rerun")') || !ocr.includes("window.confirm")) {
  throw new Error("OCR workbench must expose a confirmed per-page Phase A re-run action.");
}

if (!ocr.includes("onPageBubblesChange(") || !ocr.includes("result.bubbles")) {
  throw new Error("OCR re-detect must replace the parent PageResult bubble list.");
}

if (!ocr.includes('"ocr.manualTranslation"') || !ocr.includes("updateRegionTranslation")) {
  throw new Error("OCR workbench must save manual translations through metadata.");
}

if (!jobHook.includes("delete nextTargetEdits[pageNumber]")) {
  throw new Error("Replacing a page bubble list must clear edits keyed by stale numeric IDs.");
}

if (!translate.includes("usePageMetadataEditor") || !translate.includes("updateRegionTranslation")) {
  throw new Error("Translate workbench must persist translations through metadata.");
}

if (!translate.includes('t("translate.save")') || !translate.includes('t("translate.render")') || !translate.includes('t("translate.translateMissing")')) {
  throw new Error("Translate workbench must expose save, render, and translate-missing actions.");
}

if (!translate.includes('region.render?.status !== "rendered"') || !translate.includes('setPreviewKey("final")')) {
  throw new Error("Apply must verify rendered regions and switch to the final preview.");
}

if (!artworkVisibility.includes("useSyncExternalStore") || !compareCanvas.includes("onClick={toggleArtworkHidden}") || !compareCanvas.includes("artworkHidden ? \"invisible\"")) {
  throw new Error("The workspace compare view must share the session artwork privacy toggle.");
}

if (!translate.includes("onClick={toggleArtworkHidden}") || !previewTabs.includes("const artworkHidden = useArtworkHidden()") || !previewTabs.includes('artworkHidden && "invisible"')) {
  throw new Error("OCR, Inpaint, and Translate previews must use the shared artwork visibility state.");
}

if (translate.includes("Chỉnh sửa chỉ lưu local")) {
  throw new Error("Translate workbench must not claim edits are local-only.");
}

if (!regionEditor.includes('t("regionEditor.review"') || !regionEditor.includes("processing_state")) {
  throw new Error("Region editor must expose safe processing state and review reasons.");
}

if (inpaint.includes("max-h-[45%]") || inpaint.includes("minmax(0,auto)")) {
  throw new Error("Inpaint must use bounded list/editor tracks rather than an auto-height editor.");
}

if (!inpaint.includes("grid-rows-[minmax(9rem,2fr)_minmax(12rem,3fr)]")) {
  throw new Error("Inpaint must keep independently scrollable list and editor regions.");
}

console.log("editing workbenches integration: ok");
