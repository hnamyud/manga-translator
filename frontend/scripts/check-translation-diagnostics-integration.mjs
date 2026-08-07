import { readFileSync } from "node:fs";

const apiClient = readFileSync(new URL("../lib/api-client.ts", import.meta.url), "utf8");
const jobHook = readFileSync(new URL("../hooks/use-translation-job.ts", import.meta.url), "utf8");
const progressLog = readFileSync(new URL("../components/progress-log.tsx", import.meta.url), "utf8");
const sidebar = readFileSync(new URL("../components/workspace-sidebar.tsx", import.meta.url), "utf8");
const translate = readFileSync(new URL("../components/translate-workbench.tsx", import.meta.url), "utf8") +
  readFileSync(new URL("../components/region-card.tsx", import.meta.url), "utf8") +
  readFileSync(new URL("../lib/translate-review.ts", import.meta.url), "utf8");
const reviewApproval = readFileSync(new URL("../lib/review-approval.ts", import.meta.url), "utf8");

if (!apiClient.includes("export type PageDiagnostics")) {
  throw new Error("api-client must expose the additive PageDiagnostics contract.");
}

if (!/export type JobEvent[\s\S]*diagnostics\?: PageDiagnostics/.test(apiClient)) {
  throw new Error("JobEvent must carry optional page diagnostics.");
}

if (!/export type PageResult[\s\S]*diagnostics\?: PageDiagnostics/.test(apiClient)) {
  throw new Error("PageResult must retain optional page diagnostics.");
}

if (!/event\.type === "page_done"[\s\S]*event\.diagnostics/.test(jobHook)) {
  throw new Error("Translation job hook must retain page_done diagnostics.");
}

if (!progressLog.includes("progress.diagnostics") || !progressLog.includes("counts.translation_invalid")) {
  throw new Error("Progress log must explain preserved and invalid translations.");
}

if (!sidebar.includes("diagnosticBadge") || !sidebar.includes('ok: "quality.ok"')) {
  throw new Error("Workspace sidebar must show the page quality badge, including ok pages.");
}

if (!sidebar.includes("sidebar.attention")) {
  throw new Error("Workspace sidebar must expose attention filter chip.");
}

for (const label of ["Cần review", "Chưa dịch", "SFX", "Chữ ngoài bóng"]) {
  if (!translate.includes(label)) {
    throw new Error(`Translate workbench must expose the \"${label}\" diagnostic label.`);
  }
}

if (!translate.includes("translation_diagnostics") || !reviewApproval.includes("review_reasons")) {
  throw new Error("Translate workbench must expose per-region diagnostics.");
}

if (
  !translate.includes("targetLanguage: TargetLanguage") ||
  !translate.includes("TRANSLATION_ONLY_REASONS") ||
  !translate.includes("effectiveReviewReasons(region, targetLanguage)")
) {
  throw new Error("Translate workbench must mirror target-aware backend translation eligibility.");
}

console.log("translation diagnostics integration: ok");
