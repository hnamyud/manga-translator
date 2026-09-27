import { PageMetadata, Region } from "@/lib/api-client";
import { effectiveReviewReasons, needsReview } from "@/lib/review-approval";
import type { UiLanguage } from "@/lib/i18n";

export type RegionFilter = "all" | "review" | "untranslated" | "translated" | "sfx";

export const REGION_FILTER_LABELS: Record<RegionFilter, string> = {
  all: "Tất cả",
  review: "Cần review",
  untranslated: "Chưa dịch",
  translated: "Đã dịch",
  sfx: "SFX",
};

export const REGION_TYPE_LABELS: Record<string, string> = {
  dialogue: "Hội thoại",
  ambient: "Chữ ngoài bóng",
  sfx: "SFX",
};

export const REVIEW_REASON_LABELS: Record<string, string> = {
  translation_invalid: "Bản dịch không vượt qua kiểm tra",
  translation_unverified: "Bản dịch chưa được kiểm tra hết, cần đối chiếu",
  low_confidence: "Độ tin cậy nhận diện vùng thấp",
  missing_text_boxes: "Không tìm thấy hộp chữ",
  bubble_unverified: "Biên bóng thoại chưa được xác minh",
  fallback_only: "Chỉ detector dự phòng nhận ra",
  fallback_detection: "Chỉ detector dự phòng nhận ra",
  class_conflict: "Các detector phân loại khác nhau",
  ambient_sfx_ambiguous: "Chưa chắc là chữ ngoài bóng hay SFX",
  ambiguous_owner: "Chưa xác định vùng chữ thuộc bóng nào",
  mask_incomplete: "Mask xóa chữ chưa an toàn",
  mask_invalid: "Mask xóa chữ không hợp lệ",
  layout_unfit: "Bản dịch không vừa vùng render",
  font_unavailable: "Không có font phù hợp",
  rendered: "Đã render",
  pending_render: "Chờ render bản dịch mới",
};

export const SKIP_REASON_LABELS: Record<string, string> = {
  sfx_excluded: "SFX được giữ nguyên",
  empty_source: "OCR không có chữ nguồn",
  translation_invalid: "Bản dịch không hợp lệ",
  review_blocked: "Đang chờ review",
  translation_missing: "Thiếu bản dịch",
  render_failed: "Render thất bại",
};

export const QUALITY_LABELS: Record<string, string> = {
  ok: "Đầy đủ",
  partial: "Một phần",
  review: "Cần review",
  preserved: "Giữ nguyên",
};

const EN_REGION_FILTER_LABELS: Record<RegionFilter, string> = {
  all: "All", review: "Needs review", untranslated: "Untranslated", translated: "Translated", sfx: "SFX",
};
const EN_REGION_TYPE_LABELS: Record<string, string> = {
  dialogue: "Dialogue", ambient: "Ambient text", sfx: "SFX",
};
const EN_REVIEW_REASON_LABELS: Record<string, string> = {
  translation_invalid: "Translation failed validation",
  translation_unverified: "Translation is not fully verified",
  low_confidence: "Low region detection confidence",
  missing_text_boxes: "No text boxes found",
  bubble_unverified: "Speech bubble boundary is unverified",
  fallback_only: "Detected only by the fallback detector",
  fallback_detection: "Detected only by the fallback detector",
  class_conflict: "Detectors disagree on classification",
  ambient_sfx_ambiguous: "Could be ambient text or SFX",
  ambiguous_owner: "Text region has no confirmed bubble owner",
  mask_incomplete: "Text removal mask may be incomplete",
  mask_invalid: "Text removal mask is invalid",
  layout_unfit: "Translation does not fit the render region",
  font_unavailable: "No suitable font is available",
  rendered: "Rendered",
  pending_render: "Awaiting render of the new translation",
};
const EN_SKIP_REASON_LABELS: Record<string, string> = {
  sfx_excluded: "SFX preserved",
  empty_source: "OCR source text is empty",
  translation_invalid: "Translation is invalid",
  review_blocked: "Waiting for review",
  translation_missing: "Translation missing",
  render_failed: "Render failed",
};
const EN_QUALITY_LABELS: Record<string, string> = {
  ok: "Complete", partial: "Partial", review: "Needs review", preserved: "Preserved",
};

export function regionFilterLabel(filter: RegionFilter, locale: UiLanguage): string {
  return (locale === "en" ? EN_REGION_FILTER_LABELS : REGION_FILTER_LABELS)[filter];
}
export function regionTypeLabel(type: string, locale: UiLanguage): string {
  return (locale === "en" ? EN_REGION_TYPE_LABELS : REGION_TYPE_LABELS)[type] ?? type;
}
export function skipReasonLabel(reason: string, locale: UiLanguage): string {
  return (locale === "en" ? EN_SKIP_REASON_LABELS : SKIP_REASON_LABELS)[reason] ?? reason.replaceAll("_", " ");
}
export function qualityLabel(quality: string, locale: UiLanguage): string {
  return (locale === "en" ? EN_QUALITY_LABELS : QUALITY_LABELS)[quality] ?? quality;
}

export const TRANSLATION_ONLY_REASONS = new Set([
  "translation_invalid",
  "translation_unverified",
  "low_confidence",
  "fallback_detection",
  "bubble_unverified",
  "mask_incomplete",
  "mask_invalid",
  "font_unavailable",
  "layout_unfit",
]);
export const FORCEABLE_REVIEW_REASONS = new Set([
  "low_confidence",
  "ocr_fallback",
  "fallback_detection",
  "bubble_unverified",
  "mask_incomplete",
]);
const SEMANTIC_REVIEW_REASONS = new Set([
  "missing_text_boxes",
  "ocr_empty",
  "class_conflict",
  "ambient_sfx_ambiguous",
  "ambiguous_owner",
  "redetect_required",
  "source_changed",
]);
const AMBIENT_CAPTION_WORDS = new Set([
  "chapter",
  "episode",
  "part",
  "end",
  "meanwhile",
  "later",
]);

export function hasTranslation(region: Region, targetLanguage: string): boolean {
  return Boolean(String(region.translations?.[targetLanguage] ?? "").trim());
}

export function isTranslationEligible(region: Region, targetLanguage: string): boolean {
  const hasTextBoxes = Array.isArray(region.text_boxes) && region.text_boxes.length > 0;
  const sourceText = region.source_text?.trim() ?? "";
  if (region.type === "sfx" || !sourceText || !hasTextBoxes) return false;

  const words = sourceText.match(/\p{L}+/gu) ?? [];
  const classification = region.render?.post_ocr_classification;
  const clearProse = Boolean(
    classification &&
    typeof classification === "object" &&
    "clear_prose" in classification &&
    classification.clear_prose,
  );
  const proseEvident =
    words.length >= 3 ||
    words.some((word) => AMBIENT_CAPTION_WORDS.has(word.toLowerCase())) ||
    clearProse;
  const reasons = effectiveReviewReasons(region, targetLanguage);
  const semanticReasons = reasons.filter((reason) => SEMANTIC_REVIEW_REASONS.has(reason));
  const classConflictAllowed =
    semanticReasons.length === 1 &&
    semanticReasons[0] === "class_conflict" &&
    proseEvident;
  if (semanticReasons.length > 0 && !classConflictAllowed) return false;
  if (
    reasons.some(
      (reason) =>
        !TRANSLATION_ONLY_REASONS.has(reason) &&
        !(classConflictAllowed && reason === "class_conflict"),
    )
  ) return false;
  if (region.type === "dialogue") return true;
  return proseEvident || /[぀-ヿ㐀-鿿가-힯]/u.test(sourceText);
}

export function matchesFilter(region: Region, filter: RegionFilter, targetLanguage: string): boolean {
  if (filter === "review") return needsReview(region, targetLanguage);
  if (filter === "untranslated") {
    return isTranslationEligible(region, targetLanguage) && !hasTranslation(region, targetLanguage);
  }
  if (filter === "translated") return hasTranslation(region, targetLanguage);
  if (filter === "sfx") return region.type === "sfx";
  return true;
}

export function readableReason(reason: string, locale: UiLanguage = "vi"): string {
  return (locale === "en" ? EN_REVIEW_REASON_LABELS : REVIEW_REASON_LABELS)[reason] ?? reason.replaceAll("_", " ");
}

export function readableGlyphs(glyphs: string[], locale: UiLanguage = "vi"): string {
  const visible = glyphs.slice(0, 8);
  const label = visible
    .map((glyph) => `“${glyph}” (U+${glyph.codePointAt(0)?.toString(16).toUpperCase().padStart(4, "0")})`)
    .join(", ");
  return glyphs.length > visible.length
    ? locale === "en" ? `${label} and ${glyphs.length - visible.length} more characters` : `${label} và ${glyphs.length - visible.length} ký tự khác`
    : label;
}

export function withRegionFontOverride(
  metadata: PageMetadata,
  regionId: string | number,
  fontId: string,
  requestedFontId: string | null,
  missingGlyphs: string[],
): PageMetadata {
  return {
    ...metadata,
    regions: (metadata.regions ?? []).map((region) =>
      String(region.id) === String(regionId)
        ? {
            ...region,
            render: {
              ...(region.render ?? {}),
              font_id: fontId,
              font_source: "override",
              requested_font_id: requestedFontId,
              missing_glyphs: missingGlyphs,
            },
          }
        : region,
    ),
  };
}
