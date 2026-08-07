import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const inspector = readFileSync(new URL("../components/inspector-panel.tsx", import.meta.url), "utf8");
const ocr = readFileSync(new URL("../components/ocr-workbench.tsx", import.meta.url), "utf8");
const inpaint = readFileSync(new URL("../components/inpaint-workbench.tsx", import.meta.url), "utf8");
const translate = readFileSync(new URL("../components/translate-workbench.tsx", import.meta.url), "utf8");
const stage = readFileSync(new URL("../components/stage-workbench.tsx", import.meta.url), "utf8");
const glossary = readFileSync(new URL("../components/chapter-glossary-editor.tsx", import.meta.url), "utf8");
const jobHook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const settings = readFileSync(new URL("../components/settings-view.tsx", import.meta.url), "utf8");
const compare = readFileSync(new URL("../components/compare-canvas.tsx", import.meta.url), "utf8");
const reviewApproval = readFileSync(new URL("../lib/review-approval.ts", import.meta.url), "utf8");

for (const code of ["vi", "en", "es", "fr", "de", "pt", "id", "it"]) {
  if (!apiClient.includes(`code: "${code}"`)) {
    throw new Error(`Target-language registry must include ${code}.`);
  }
}

if (!apiClient.includes('requestJson<TargetLanguageRegistry>("/api/languages")')) {
  throw new Error("Frontend must load the backend target-language registry.");
}

for (const contract of [
  /startTranslateJob[\s\S]*target_lang\?: TargetLanguage/,
  /exportArchive[\s\S]*target_lang\?: TargetLanguage/,
  /getPageArtifacts[\s\S]*target_lang\?: TargetLanguage/,
  /regeneratePage[\s\S]*target_lang: TargetLanguage/,
  /redetectPage[\s\S]*target_lang\?: TargetLanguage/,
]) {
  if (!contract.test(apiClient)) {
    throw new Error(`Missing target-aware API contract: ${contract}`);
  }
}

if (!apiClient.includes("source_text?: string") || !apiClient.includes("translated_text?: string")) {
  throw new Error("BubbleTranslation must expose dynamic source/target fields.");
}
if (!/regeneratePage[\s\S]*source_lang\?: SourceLanguage/.test(apiClient)) {
  throw new Error("Regenerate must carry the source language for pair-specific chapter context.");
}
if (!apiClient.includes("bubbleSourceText") || !apiClient.includes("bubbleTranslatedText")) {
  throw new Error("Legacy bubble aliases must be normalized in one compatibility helper.");
}

if (
  !page.includes("getTargetLanguages") ||
  !page.includes("default_target_language") ||
  !page.includes("saveDefaultTargetLanguage(language)") ||
  !apiClient.includes('"/api/settings/default-target-language"') ||
  !apiClient.includes('method: "PATCH"') ||
  !page.includes("target_lang: targetLanguage")
) {
  throw new Error("Workspace must load and persist only the selected target preference.");
}
if (!page.includes("job.resetResultsForTarget") || !jobHook.includes("editsByTarget")) {
  throw new Error("Changing targets must clear stale page state and key edits by target.");
}
if (
  !/export type PageResult[\s\S]*target_language\?/.test(apiClient) ||
  !/export type JobEvent[\s\S]*target_language\?/.test(apiClient) ||
  !jobHook.includes("activeTargetLanguageRef") ||
  !jobHook.includes("event.target_language")
) {
  throw new Error("Page results, events, and legacy events must retain the active target.");
}
for (const component of ["OcrWorkbench", "InpaintWorkbench", "TranslateWorkbench", "InspectorPanel"]) {
  const expression = new RegExp(`<${component}[\\s\\S]*?targetLanguage=\\{workspaceProps\\.targetLanguage|<${component}[\\s\\S]*?targetLanguage=\\{targetLanguage`);
  if (!expression.test(page)) {
    throw new Error(`${component} must receive the selected target language.`);
  }
}

if (!sidebar.includes('aria-label={t("sidebar.translateTo")}') || !sidebar.includes("sameLanguage")) {
  throw new Error("Sidebar must expose the target selector and block source=target.");
}
if (!sidebar.includes("disabled={running") || !sidebar.includes("font_support.ready")) {
  throw new Error("Target selection must lock while running and respect font readiness.");
}

if (!stage.includes("target_lang: targetLanguage")) {
  throw new Error("Artifact lookup must be target-aware.");
}
if (!ocr.includes("target_lang: targetLanguage") || !inpaint.includes("targetLanguage,")) {
  throw new Error("OCR and inpaint actions must use the selected target.");
}
if (
  !translate.includes("targetLanguage={targetLanguage}") ||
  !glossary.includes("getChapterContext(folderPath, sourceLanguage, targetLanguage)")
) {
  throw new Error("Translate workbench and glossary must use the selected language pair.");
}
if (
  !reviewApproval.includes("translationInvalidForTarget") ||
  !translate.includes("effectiveReviewReasons(region, targetLanguage)") ||
  /needsReview\(region\)(?!,)/.test(translate)
) {
  throw new Error("Translation review filters and badges must scope invalid status to the selected target.");
}
if (!inspector.includes("target_lang: targetLanguage") || !inspector.includes("bubbleTranslatedText")) {
  throw new Error("Export and legacy bubble rendering must use the selected target.");
}
if (
  !compare.includes("targetLanguage.toUpperCase()") ||
  compare.includes("BẢN DỊCH (VI)") ||
  compare.includes("GỐC (JP)")
) {
  throw new Error("The main comparison view must label the selected source/target dynamically.");
}
if (!settings.includes("default_target_language") || !settings.includes("SUPPORTED_TARGET_LANGUAGES")) {
  throw new Error("Settings must expose the persisted default target.");
}

for (const workbench of [ocr, inpaint, translate]) {
  if (/target_lang:\s*"vi"/.test(workbench)) {
    throw new Error("Workbench actions must not hardcode Vietnamese.");
  }
}

console.log("target language integration: ok");
