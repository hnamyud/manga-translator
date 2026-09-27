import assert from "node:assert/strict";
import { Buffer } from "node:buffer";
import { existsSync, readFileSync } from "node:fs";
import ts from "typescript";

const helperUrl = new URL("../lib/review-approval.ts", import.meta.url);
if (!existsSync(helperUrl)) {
  throw new Error("review-approval.ts missing — pure review approval helpers are required");
}

const helperSource = readFileSync(helperUrl, "utf8");
const helperJavaScript = ts.transpileModule(helperSource, {
  compilerOptions: {
    module: ts.ModuleKind.ESNext,
    target: ts.ScriptTarget.ES2022,
  },
}).outputText;
const helperModuleUrl = `data:text/javascript;base64,${Buffer.from(helperJavaScript).toString("base64")}`;

const {
  approveReviewRegionsForTarget,
  effectiveReviewReasons,
  isLowConfidenceOnlyReview,
  lowConfidenceOnlyRegionIds,
  needsReview,
  translationInvalidForTarget,
} = await import(helperModuleUrl);

for (const [name, value] of Object.entries({
  approveReviewRegionsForTarget,
  effectiveReviewReasons,
  isLowConfidenceOnlyReview,
  lowConfidenceOnlyRegionIds,
  needsReview,
  translationInvalidForTarget,
})) {
  assert.equal(typeof value, "function", `review-approval.ts must export ${name}`);
}

const reviewRegion = (id, reviewReasons, extra = {}) => ({
  id,
  processing_state: "review",
  review_reasons: reviewReasons,
  source_text: `source ${id}`,
  text_boxes: [[0, 0, 10, 10]],
  translations: { vi: `bản dịch ${id}` },
  ...extra,
});

// Effective reasons are target-scoped. A legacy translation_invalid mirror must
// not block approval for vi when only another target still has an invalid result.
const foreignTargetInvalid = reviewRegion(
  "foreign-invalid",
  ["low_confidence", "translation_invalid"],
  {
    translation_diagnostics: {
      en: { status: "translation_invalid", errors: ["foreign target"] },
    },
  },
);
const activeTargetInvalid = reviewRegion(
  "active-invalid",
  ["low_confidence", "translation_invalid"],
  {
    translation_diagnostics: {
      vi: { status: "translation_invalid", errors: ["active target"] },
    },
  },
);
const legacyInvalid = reviewRegion(
  "legacy-invalid",
  ["low_confidence", "translation_invalid"],
);
const diagnosticOnlyActiveInvalid = reviewRegion(
  "diagnostic-only-active-invalid",
  ["low_confidence"],
  {
    translation_diagnostics: {
      vi: { status: "translation_invalid", errors: ["stale reason mirror"] },
    },
  },
);

assert.equal(translationInvalidForTarget(activeTargetInvalid, "vi"), true);
assert.equal(translationInvalidForTarget(foreignTargetInvalid, "vi"), false);
assert.equal(translationInvalidForTarget(legacyInvalid, "vi"), true);
assert.deepEqual(effectiveReviewReasons(foreignTargetInvalid, "vi"), ["low_confidence"]);
assert.deepEqual(
  new Set(effectiveReviewReasons(activeTargetInvalid, "vi")),
  new Set(["low_confidence", "translation_invalid"]),
);
assert.deepEqual(
  new Set(effectiveReviewReasons(diagnosticOnlyActiveInvalid, "vi")),
  new Set(["low_confidence", "translation_invalid"]),
  "effective reasons must surface a target diagnostic even when its raw mirror is stale",
);

assert.equal(needsReview(reviewRegion("low", ["low_confidence"]), "vi"), true);
assert.equal(needsReview({ id: "ready", processing_state: "ready", review_reasons: [] }, "vi"), false);
assert.equal(needsReview({ id: "empty-review", processing_state: "review", review_reasons: [] }, "vi"), true);
const qaBlocked = reviewRegion("qa-blocked", [], {
  processing_state: "ready",
  translation_diagnostics: {
    vi: { status: "translated", errors: ["semantic_qa_failed:qa-blocked"] },
  },
});
assert.deepEqual(effectiveReviewReasons(qaBlocked, "vi"), ["translation_unverified"]);
assert.equal(needsReview(qaBlocked, "vi"), true);
assert.equal(needsReview({
  ...qaBlocked,
  render: { manual_review_approved_targets: ["vi"] },
}, "vi"), false);

// Batch eligibility is deliberately narrow: the effective reason set must be
// exactly {low_confidence}. Mixed and safety-sensitive reasons are never selected.
assert.equal(isLowConfidenceOnlyReview(reviewRegion("low", ["low_confidence"]), "vi"), true);
assert.equal(isLowConfidenceOnlyReview(foreignTargetInvalid, "vi"), true);
assert.equal(
  isLowConfidenceOnlyReview(reviewRegion("mixed-mask", ["low_confidence", "mask_incomplete"]), "vi"),
  false,
);
assert.equal(
  isLowConfidenceOnlyReview(reviewRegion("mixed-invalid-mask", ["low_confidence", "mask_invalid"]), "vi"),
  false,
);
assert.equal(
  isLowConfidenceOnlyReview(reviewRegion("mixed-font", ["low_confidence", "font_unavailable"]), "vi"),
  false,
);
assert.equal(
  isLowConfidenceOnlyReview(reviewRegion("mixed-layout", ["low_confidence", "layout_unfit"]), "vi"),
  false,
);
assert.equal(isLowConfidenceOnlyReview(activeTargetInvalid, "vi"), false);
assert.equal(isLowConfidenceOnlyReview(legacyInvalid, "vi"), false);
assert.equal(
  isLowConfidenceOnlyReview(diagnosticOnlyActiveInvalid, "vi"),
  false,
  "batch approval must fail closed when target diagnostics are invalid but the legacy reason mirror is stale",
);
assert.equal(isLowConfidenceOnlyReview(reviewRegion("mask-only", ["mask_incomplete"]), "vi"), false);

const batchMetadata = {
  version: 2,
  regions: [
    reviewRegion("low", ["low_confidence"]),
    reviewRegion("mixed-mask", ["low_confidence", "mask_incomplete"]),
    reviewRegion("mixed-invalid-mask", ["low_confidence", "mask_invalid"]),
    reviewRegion("mixed-font", ["low_confidence", "font_unavailable"]),
    reviewRegion("mixed-layout", ["low_confidence", "layout_unfit"]),
    reviewRegion("mask-only", ["mask_incomplete"]),
    activeTargetInvalid,
    legacyInvalid,
    diagnosticOnlyActiveInvalid,
    foreignTargetInvalid,
    { id: "already-ready", processing_state: "ready", review_reasons: [] },
  ],
};
const batchIds = lowConfidenceOnlyRegionIds(batchMetadata, "vi");
assert.deepEqual(
  batchIds,
  ["low", "foreign-invalid"],
  "batch approve must select only regions whose effective reasons are exactly low_confidence",
);
assert.deepEqual(lowConfidenceOnlyRegionIds({
  regions: [reviewRegion("missing-box", ["low_confidence"], { text_boxes: [] })],
}, "vi"), []);

// Single approval clears the selected region state/reasons without mutating the
// input snapshot or unrelated region data.
const singleInput = {
  version: 2,
  regions: [
    reviewRegion("selected", ["low_confidence"], { custom_field: { keep: true } }),
    reviewRegion("other", ["mask_incomplete"]),
  ],
};
const singleBefore = structuredClone(singleInput);
const singleResult = approveReviewRegionsForTarget(singleInput, "vi", ["selected"]);
assert.deepEqual(singleResult.approvedRegionIds, ["selected"]);
const singleApproved = singleResult.metadata;
const selected = singleApproved.regions.find((region) => region.id === "selected");
const other = singleApproved.regions.find((region) => region.id === "other");

assert.equal(selected.processing_state, "ready");
assert.deepEqual(selected.review_reasons, []);
assert.deepEqual(selected.custom_field, { keep: true });
assert.deepEqual(other, singleBefore.regions[1]);
assert.deepEqual(singleInput, singleBefore, "approval helper must not mutate the current editor snapshot");

// A target-scoped invalid diagnostic is authoritative even when the legacy raw
// reason mirror is stale. Explicit single approval must resolve that diagnostic,
// clear the remaining reason, and make the region ready.
const missingMirrorInput = {
  version: 2,
  regions: [
    reviewRegion("missing-invalid-mirror", ["low_confidence"], {
      translation_diagnostics: {
        vi: { status: "translation_invalid", errors: ["stale reason mirror"] },
      },
    }),
  ],
};
const missingMirrorBefore = structuredClone(missingMirrorInput);
const missingMirrorResult = approveReviewRegionsForTarget(
  missingMirrorInput,
  "vi",
  ["missing-invalid-mirror"],
);
const missingMirrorApproved = missingMirrorResult.metadata.regions[0];

assert.deepEqual(missingMirrorResult.approvedRegionIds, ["missing-invalid-mirror"]);
assert.equal(missingMirrorApproved.processing_state, "ready");
assert.deepEqual(missingMirrorApproved.review_reasons, []);
assert.equal(
  translationInvalidForTarget(missingMirrorApproved, "vi"),
  false,
  "single approval must resolve an active-target invalid diagnostic even when its raw mirror is missing",
);
assert.notEqual(
  missingMirrorApproved.translation_diagnostics?.vi?.status,
  "translation_invalid",
);
assert.deepEqual(
  missingMirrorInput,
  missingMirrorBefore,
  "resolving a stale target diagnostic must not mutate the input snapshot",
);

// When both the current and another target are invalid, approval resolves only
// the current target. The legacy mirror/state remain for the foreign target,
// while effective reasons for the approved target become empty.
const currentAndForeignInput = {
  version: 2,
  regions: [
    reviewRegion("current-and-foreign-invalid", ["translation_invalid"], {
      translation_diagnostics: {
        vi: { status: "translation_invalid", errors: ["current target"] },
        en: { status: "translation_invalid", errors: ["foreign target"] },
      },
    }),
  ],
};
const currentAndForeignBefore = structuredClone(currentAndForeignInput);
const currentAndForeignResult = approveReviewRegionsForTarget(
  currentAndForeignInput,
  "vi",
  ["current-and-foreign-invalid"],
);
const currentAndForeignApproved = currentAndForeignResult.metadata.regions[0];

assert.deepEqual(currentAndForeignResult.approvedRegionIds, ["current-and-foreign-invalid"]);
assert.equal(currentAndForeignApproved.processing_state, "review");
assert.deepEqual(currentAndForeignApproved.review_reasons, ["translation_invalid"]);
assert.equal(translationInvalidForTarget(currentAndForeignApproved, "vi"), false);
assert.deepEqual(effectiveReviewReasons(currentAndForeignApproved, "vi"), []);
assert.notEqual(
  currentAndForeignApproved.translation_diagnostics?.vi?.status,
  "translation_invalid",
);
assert.deepEqual(
  currentAndForeignApproved.translation_diagnostics?.en,
  currentAndForeignBefore.regions[0].translation_diagnostics.en,
);
assert.deepEqual(
  currentAndForeignInput,
  currentAndForeignBefore,
  "target-scoped approval must not mutate the input snapshot",
);

const blankInvalid = reviewRegion(
  "blank-invalid",
  ["translation_invalid"],
  {
    translations: { vi: "   " },
    translation_diagnostics: {
      vi: { status: "translation_invalid", errors: ["empty target"] },
    },
  },
);
const blankInvalidResult = approveReviewRegionsForTarget(
  { regions: [blankInvalid] },
  "vi",
  [blankInvalid.id],
);
assert.deepEqual(
  blankInvalidResult.approvedRegionIds,
  [],
  "single approval must require non-empty target text before resolving translation_invalid",
);
assert.deepEqual(blankInvalidResult.metadata.regions[0], blankInvalid);

// Running the batch transformer with the selector's IDs must leave every mixed
// or safety-sensitive region untouched. If another target remains invalid, only
// low_confidence is removed and that region stays in review.
const batchBefore = structuredClone(batchMetadata);
const batchResult = approveReviewRegionsForTarget(batchMetadata, "vi", batchIds);
assert.deepEqual(batchResult.approvedRegionIds, ["low", "foreign-invalid"]);
const batchApproved = batchResult.metadata;
const approvedById = new Map(batchApproved.regions.map((region) => [region.id, region]));
const beforeById = new Map(batchBefore.regions.map((region) => [region.id, region]));

assert.equal(approvedById.get("low").processing_state, "ready");
assert.deepEqual(approvedById.get("low").review_reasons, []);
assert.equal(approvedById.get("foreign-invalid").processing_state, "review");
assert.deepEqual(approvedById.get("foreign-invalid").review_reasons, ["translation_invalid"]);
assert.deepEqual(
  approvedById.get("foreign-invalid").translation_diagnostics,
  beforeById.get("foreign-invalid").translation_diagnostics,
);

for (const id of [
  "mixed-mask",
  "mixed-invalid-mask",
  "mixed-font",
  "mixed-layout",
  "mask-only",
  "active-invalid",
  "legacy-invalid",
  "diagnostic-only-active-invalid",
  "already-ready",
]) {
  assert.deepEqual(
    approvedById.get(id),
    beforeById.get(id),
    `batch approve must not change ${id}`,
  );
}

const hookSrc = readFileSync(
  new URL("../hooks/use-page-metadata-editor.ts", import.meta.url),
  "utf8",
);
const translateSrc = readFileSync(
  new URL("../components/translate-workbench.tsx", import.meta.url),
  "utf8",
) + readFileSync(
  new URL("../components/region-card.tsx", import.meta.url),
  "utf8",
) + readFileSync(
  new URL("../lib/translate-review.ts", import.meta.url),
  "utf8",
);
const apiClientSrc = readFileSync(
  new URL("../lib/api-client.ts", import.meta.url),
  "utf8",
);

if (!hookSrc.includes("metadataOverride")) {
  throw new Error("metadata editor regenerate must accept an exact metadataOverride snapshot");
}

const regenerateBody = hookSrc.match(
  /async function regenerate\([\s\S]*?\r?\n  }\r?\n\r?\n  return \{/,
)?.[0];
if (!regenerateBody) {
  throw new Error("could not inspect metadata editor regenerate implementation");
}
if (!/metadataOverride\s*\?\?\s*metadata/.test(regenerateBody)) {
  throw new Error("regenerate must prefer metadataOverride over the stale React metadata closure");
}
const saveIndex = regenerateBody.indexOf("await savePageMetadata");
const renderIndex = regenerateBody.indexOf("await regeneratePage");
if (saveIndex < 0 || renderIndex < 0 || saveIndex >= renderIndex) {
  throw new Error("approve path must save the approved metadata snapshot before page regeneration");
}

for (const contract of [
  "approveReviewRegionsForTarget",
  "lowConfidenceOnlyRegionIds",
  "handleApproveRegion",
  "handleBatchApproveLowConfidence",
  "requiresTranslationBeforeApproval",
  "metadataRefreshError",
  "reviewOverrideRegionIds",
  "FORCEABLE_REVIEW_REASONS",
  't("regionCard.approve")',
  't("translate.approveAll")',
  "matchFont",
  "withRegionFontOverride",
  "missing_glyphs",
  'font_source: "override"',
  't("regionCard.changeFont")',
  "&v=${artifactVersion}",
]) {
  if (!translateSrc.includes(contract)) {
    throw new Error(`translate workbench missing review approval integration: ${contract}`);
  }
}
if (!/regenerate\(\{[\s\S]*?metadataOverride:/.test(translateSrc)) {
  throw new Error("translate approval actions must regenerate from the approved metadata snapshot");
}
if (
  !/regenerate\(\{[\s\S]*?reviewOverrideRegionIds,/.test(translateSrc) ||
  !/review_override_region_ids:\s*reviewOverrideRegionIds\?\.map\(String\)/.test(hookSrc) ||
  !/review_override_region_ids\?:\s*string\[\]/.test(apiClientSrc)
) {
  throw new Error(
    "explicitly approved visual-review region IDs must flow from the workbench through the hook and API client",
  );
}
if (
  !/const forceRendered\s*=[\s\S]*?forcedOverride\?\.inpaint_committed === true[\s\S]*?forcedOverride\?\.resolved === true[\s\S]*?region\.render\?\.inpaint_committed === true[\s\S]*?renderStatus === "rendered"/.test(
    translateSrc,
  )
) {
  throw new Error(
    "the forced-render badge must require resolved nested audit, current top-level inpaint proof, and rendered status",
  );
}
if (!apiClientSrc.includes('"/api/fonts/match"')) {
  throw new Error("font fallback approval must use the server-side glyph matcher");
}
if (!hookSrc.includes("setArtifactVersion(Date.now())")) {
  throw new Error("regeneration must invalidate same-path artifact previews");
}

console.log("review approval integration: ok");
