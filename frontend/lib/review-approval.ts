import type { PageMetadata, Region } from "@/lib/api-client";

const TRANSLATION_INVALID = "translation_invalid";
const LOW_CONFIDENCE = "low_confidence";

export type ReviewApprovalResult = {
  metadata: PageMetadata;
  approvedRegionIds: Array<string | number>;
};

export function translationInvalidForTarget(
  region: Region,
  targetLanguage: string,
): boolean {
  const diagnostics = region.translation_diagnostics ?? {};
  const targetDiagnostics = diagnostics[targetLanguage];
  if (targetDiagnostics) {
    return targetDiagnostics.status === TRANSLATION_INVALID;
  }
  const hasScopedInvalid = Object.values(diagnostics).some(
    (item) => item?.status === TRANSLATION_INVALID,
  );
  return Boolean(region.review_reasons?.includes(TRANSLATION_INVALID)) && !hasScopedInvalid;
}

export function effectiveReviewReasons(
  region: Region,
  targetLanguage: string,
): string[] {
  const reasons = new Set(region.review_reasons ?? []);
  if (translationInvalidForTarget(region, targetLanguage)) {
    reasons.add(TRANSLATION_INVALID);
  } else {
    reasons.delete(TRANSLATION_INVALID);
  }
  const approvedTargets = region.render?.manual_review_approved_targets;
  const semanticQaBlocked = (region.translation_diagnostics?.[targetLanguage]?.errors ?? [])
    .some((error) => error.startsWith("semantic_qa_failed:") || error.startsWith("semantic_qa_unavailable:"));
  if (
    semanticQaBlocked &&
    !(Array.isArray(approvedTargets) && approvedTargets.includes(targetLanguage))
  ) {
    reasons.add("translation_unverified");
  }
  return [...reasons];
}

export function needsReview(region: Region, targetLanguage: string): boolean {
  const reasons = effectiveReviewReasons(region, targetLanguage);
  return (
    translationInvalidForTarget(region, targetLanguage) ||
    reasons.length > 0 ||
    (region.processing_state === "review" && !(region.review_reasons?.length ?? 0))
  );
}

export function isLowConfidenceOnlyReview(
  region: Region,
  targetLanguage: string,
): boolean {
  if (translationInvalidForTarget(region, targetLanguage)) {
    return false;
  }
  const reasons = effectiveReviewReasons(region, targetLanguage);
  return reasons.length === 1 && reasons[0] === LOW_CONFIDENCE;
}

export function hasRenderInputs(region: Region, targetLanguage: string): boolean {
  return (
    region.type !== "sfx" &&
    Array.isArray(region.text_boxes) && region.text_boxes.length > 0 &&
    Boolean(region.source_text?.trim()) &&
    Boolean(region.translations?.[targetLanguage]?.trim())
  );
}

export function lowConfidenceOnlyRegionIds(
  metadata: PageMetadata,
  targetLanguage: string,
): Array<string | number> {
  return (metadata.regions ?? [])
    .filter((region) =>
      isLowConfidenceOnlyReview(region, targetLanguage) &&
      hasRenderInputs(region, targetLanguage),
    )
    .map((region) => region.id);
}

export function approveReviewRegionsForTarget(
  metadata: PageMetadata,
  targetLanguage: string,
  regionIds: Iterable<string | number>,
): ReviewApprovalResult {
  const requestedIds = new Set(Array.from(regionIds, (id) => String(id)));
  const approvedRegionIds: Array<string | number> = [];

  const regions = (metadata.regions ?? []).map((region) => {
    if (
      !requestedIds.has(String(region.id)) ||
      !needsReview(region, targetLanguage) ||
      (
        translationInvalidForTarget(region, targetLanguage) &&
        !String(region.translations?.[targetLanguage] ?? "").trim()
      )
    ) {
      return region;
    }

    approvedRegionIds.push(region.id);
    return approveRegionForTarget(region, targetLanguage);
  });

  return {
    metadata: {
      ...metadata,
      regions,
    },
    approvedRegionIds,
  };
}

function approveRegionForTarget(
  region: Region,
  targetLanguage: string,
): Region {
  const approvedReasons = new Set(effectiveReviewReasons(region, targetLanguage));
  const approvesTargetTranslationInvalid = translationInvalidForTarget(
    region,
    targetLanguage,
  );
  const nextReasons = (region.review_reasons ?? []).filter(
    (reason) => !approvedReasons.has(reason),
  );

  let nextDiagnostics = region.translation_diagnostics;
  if (
    approvesTargetTranslationInvalid &&
    nextDiagnostics?.[targetLanguage]?.status === TRANSLATION_INVALID
  ) {
    nextDiagnostics = { ...nextDiagnostics };
    delete nextDiagnostics[targetLanguage];

    const invalidForAnotherTarget = Object.values(nextDiagnostics).some(
      (item) => item?.status === TRANSLATION_INVALID,
    );
    if (
      invalidForAnotherTarget &&
      !nextReasons.includes(TRANSLATION_INVALID)
    ) {
      nextReasons.push(TRANSLATION_INVALID);
    }
  }

  return {
    ...region,
    processing_state: nextReasons.length > 0 ? "review" : "ready",
    review_reasons: nextReasons,
    ...(nextDiagnostics === region.translation_diagnostics
      ? {}
      : { translation_diagnostics: nextDiagnostics }),
  };
}
