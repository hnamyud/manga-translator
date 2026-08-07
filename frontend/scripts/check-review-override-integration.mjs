import { readFileSync } from "node:fs";

const page = readFileSync(new URL("../app/page.tsx", import.meta.url), "utf8");
const sidebar = readFileSync(
  new URL("../components/workspace-sidebar.tsx", import.meta.url),
  "utf8",
);
const jobHook = readFileSync(
  new URL("../hooks/use-translation-job.ts", import.meta.url),
  "utf8",
);
const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const translate = readFileSync(
  new URL("../components/translate-workbench.tsx", import.meta.url),
  "utf8",
) + readFileSync(
  new URL("../components/region-card.tsx", import.meta.url),
  "utf8",
);
const previewTabs = readFileSync(
  new URL("../components/ui/preview-tabs.tsx", import.meta.url),
  "utf8",
);

if (!sidebar.includes("useState(false)") || !sidebar.includes("ignoreReviewWarnings")) {
  throw new Error("Review override checkbox must be opt-in and default to false.");
}
if (
  !sidebar.includes('type="checkbox"') ||
  !sidebar.includes("sidebar.ignoreReview") ||
  !sidebar.includes("sidebar.ignoreReviewHint")
) {
  throw new Error("Workspace must expose the one-job review override with a risk warning.");
}
if (
  !sidebar.includes("onClick={() => void handleStart()}") ||
  !/if \(await onStart\(reviewOverride\)\) \{\s*setIgnoreReviewWarnings\(false\)/.test(sidebar) ||
  !jobHook.includes("return true;") ||
  !jobHook.includes("return false;")
) {
  throw new Error("The checkbox must reset only after the start request is accepted.");
}
for (const source of [page, jobHook, apiClient]) {
  if (!source.includes("ignore_review_warnings")) {
    throw new Error("Review override must flow from Home through the API request.");
  }
}
if (sidebar.includes("localStorage") || sidebar.includes("defaultChecked")) {
  throw new Error("The destructive override must not persist or default to enabled.");
}

for (const contract of [
  "PreviewTabs",
  'key: "final"',
  'key: "source"',
  'key: "mask"',
  'key: "clean"',
  "mask_debug_path",
  "clean_image_path",
  't("regionCard.viewMask")',
  't("regionCard.noMask")',
  't("translate.maskHint")',
  "effectivePreviewKey",
  't("regionCard.forceRendered")',
  't("regionCard.overrideDetail"',
  "&v=${artifactVersion}",
]) {
  if (!translate.includes(contract)) {
    throw new Error(`Translate mask preview is missing contract: ${contract}`);
  }
}
if (
  !translate.includes('effectivePreviewKey === "mask"') ||
  !translate.includes("value={effectivePreviewKey}")
) {
  throw new Error("Mask help text and preview tabs must share the same valid fallback key.");
}
if (
  !previewTabs.includes("value?: string") ||
  !previewTabs.includes("onValueChange?: (value: string) => void") ||
  !previewTabs.includes("onValueChange={handleValueChange}")
) {
  throw new Error("PreviewTabs must support controlled selection for the Xem mask action.");
}

console.log("review override + mask preview integration: ok");
