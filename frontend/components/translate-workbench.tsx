"use client";

import { useMemo, useRef, useState } from "react";
import { toast } from "sonner";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import {
  imageUrl,
  matchFont,
  PageArtifacts,
  PageDiagnostics,
  PageMetadata,
  PageResult,
  Provider,
  Region,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { PreviewTabs, PreviewOption } from "@/components/ui/preview-tabs";
import { ChapterGlossaryEditor } from "@/components/chapter-glossary-editor";
import { cn } from "@/lib/utils";
import {
  approveReviewRegionsForTarget,
  effectiveReviewReasons,
  isLowConfidenceOnlyReview,
  lowConfidenceOnlyRegionIds,
  needsReview,
  translationInvalidForTarget,
} from "@/lib/review-approval";

type TranslateWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  modelName: string;
  onPageBubblesChange: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
    diagnostics?: PageDiagnostics | null,
  ) => void;
};

type RegionFilter = "all" | "review" | "untranslated" | "translated" | "sfx";

const REGION_FILTER_LABELS: Record<RegionFilter, string> = {
  all: "Tất cả",
  review: "Cần review",
  untranslated: "Chưa dịch",
  translated: "Đã dịch",
  sfx: "SFX",
};

const REGION_TYPE_LABELS: Record<string, string> = {
  dialogue: "Hội thoại",
  ambient: "Chữ ngoài bóng",
  sfx: "SFX",
};

const REVIEW_REASON_LABELS: Record<string, string> = {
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
};

const SKIP_REASON_LABELS: Record<string, string> = {
  sfx_excluded: "SFX được giữ nguyên",
  empty_source: "OCR không có chữ nguồn",
  translation_invalid: "Bản dịch không hợp lệ",
  review_blocked: "Đang chờ review",
  translation_missing: "Thiếu bản dịch",
  render_failed: "Render thất bại",
};

const QUALITY_LABELS: Record<string, string> = {
  ok: "Đầy đủ",
  partial: "Một phần",
  review: "Cần review",
  preserved: "Giữ nguyên",
};

const TRANSLATION_ONLY_REASONS = new Set([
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
const FORCEABLE_REVIEW_REASONS = new Set([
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

function hasTranslation(region: Region, targetLanguage: string): boolean {
  return Boolean(String(region.translations?.[targetLanguage] ?? "").trim());
}

function isTranslationEligible(region: Region, targetLanguage: string): boolean {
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
  return proseEvident || /[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]/u.test(sourceText);
}

function matchesFilter(region: Region, filter: RegionFilter, targetLanguage: string): boolean {
  if (filter === "review") return needsReview(region, targetLanguage);
  if (filter === "untranslated") {
    return isTranslationEligible(region, targetLanguage) && !hasTranslation(region, targetLanguage);
  }
  if (filter === "translated") return hasTranslation(region, targetLanguage);
  if (filter === "sfx") return region.type === "sfx";
  return true;
}

function diagnosticErrorCodes(diagnostics: PageDiagnostics): string[] {
  const codes = diagnostics.validation.error_codes;
  return Array.isArray(codes) ? codes : Object.keys(codes);
}

function readableReason(reason: string): string {
  return REVIEW_REASON_LABELS[reason] ?? reason.replaceAll("_", " ");
}

function readableGlyphs(glyphs: string[]): string {
  const visible = glyphs.slice(0, 8);
  const label = visible
    .map((glyph) => `“${glyph}” (U+${glyph.codePointAt(0)?.toString(16).toUpperCase().padStart(4, "0")})`)
    .join(", ");
  return glyphs.length > visible.length
    ? `${label} và ${glyphs.length - visible.length} ký tự khác`
    : label;
}

function withRegionFontOverride(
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

export function TranslateWorkbench({
  folderPath,
  selectedPage,
  pages,
  selectedPageIndex,
  onSelectPage,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  modelName,
  onPageBubblesChange,
}: TranslateWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình Dịch"
      description="Xem ảnh final, đối chiếu hội thoại gốc, chỉnh sửa và lưu bản dịch qua metadata cho trang đang chọn."
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
      pages={pages}
      selectedPageIndex={selectedPageIndex}
      onSelectPage={onSelectPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu dịch." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        if (!selectedPage) {
          return <WorkbenchMessage message="Chọn trang trong tab Tệp tin." />;
        }

        if (!artifacts) {
          return <WorkbenchMessage message="Không tìm thấy artifact dịch." />;
        }

        if (!selectedPage.page_id) {
          return <WorkbenchMessage message="Trang chưa có dữ liệu Phase A." />;
        }

        return (
          <TranslateWorkbenchBody
            key={`${folderPath.trim()}|${selectedPage.page_id}|${targetLanguage}`}
            selectedPage={selectedPage}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            pageId={selectedPage.page_id}
            provider={provider}
            style={style}
            sourceLanguage={sourceLanguage}
            targetLanguage={targetLanguage}
            modelName={modelName}
            onPageBubblesChange={onPageBubblesChange}
          />
        );
      }}
    </StageWorkbench>
  );
}

function TranslateWorkbenchBody({
  selectedPage,
  artifacts,
  folderPath,
  pageId,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  modelName,
  onPageBubblesChange,
}: {
  selectedPage: PageResult;
  artifacts: PageArtifacts;
  folderPath: string;
  pageId: string;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  modelName: string;
  onPageBubblesChange: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
    diagnostics?: PageDiagnostics | null,
  ) => void;
}) {
  const editor = usePageMetadataEditor({
    folderPath,
    pageId,
    initialArtifacts: artifacts,
    sourceLanguage,
  });
  const {
    metadata,
    artifacts: localArtifacts,
    artifactVersion,
    regions,
    loadingMetadata,
    saving,
    regenerating,
    error,
    status,
    hasJsonErrors,
    updateRegionTranslation,
    saveMetadata,
    regenerate,
  } = editor;
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("all");
  const [approvalAction, setApprovalAction] = useState<string | null>(null);
  const [previewKey, setPreviewKey] = useState("final");
  const [maskFocusRegion, setMaskFocusRegion] = useState<string | number | null>(null);
  const previewPanelRef = useRef<HTMLDivElement>(null);
  const filterCounts = useMemo<Record<RegionFilter, number>>(
    () => ({
      all: regions.length,
      review: regions.filter((region) => needsReview(region, targetLanguage)).length,
      untranslated: regions.filter(
        (region) =>
          isTranslationEligible(region, targetLanguage) &&
          !hasTranslation(region, targetLanguage),
      ).length,
      translated: regions.filter((region) => hasTranslation(region, targetLanguage)).length,
      sfx: regions.filter((region) => region.type === "sfx").length,
    }),
    [regions, targetLanguage],
  );
  const visibleRegions = useMemo(
    () => regions.filter((region) => matchesFilter(region, regionFilter, targetLanguage)),
    [regionFilter, regions, targetLanguage],
  );
  const lowConfidenceReviewIds = useMemo(
    () => metadata ? lowConfidenceOnlyRegionIds(metadata, targetLanguage) : [],
    [metadata, targetLanguage],
  );

  async function handleSave() {
    try {
      await saveMetadata();
      toast.success("Đã lưu bản dịch");
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function handleRegenerate(translateMissing: boolean) {
    if (!selectedPage) return;
    try {
      const result = await regenerate({ provider, style, translateMissing, targetLanguage });
      onPageBubblesChange(
        selectedPage.page,
        result.bubbles,
        result.artifacts.final_image_path,
        result.diagnostics,
      );
      const warnings = result.warnings ?? [];
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      } else {
        toast.success(translateMissing ? "Đã dịch phần thiếu và render lại" : "Đã render lại trang");
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function approveAndRender(
    regionIds: Array<string | number>,
    actionKey: string,
    sourceMetadata?: PageMetadata,
    options?: {
      retryWithoutApproval?: boolean;
      successMessage?: string;
    },
  ) {
    const approvalSource = sourceMetadata ?? metadata;
    if (!approvalSource || !selectedPage) return;

    const approval = options?.retryWithoutApproval
      ? {
          metadata: approvalSource,
          approvedRegionIds: (approvalSource.regions ?? [])
            .filter((region) =>
              regionIds.some((regionId) => String(regionId) === String(region.id)),
            )
            .map((region) => region.id),
        }
      : approveReviewRegionsForTarget(
          approvalSource,
          targetLanguage,
          regionIds,
        );
    if (approval.approvedRegionIds.length === 0) {
      toast.info("Không còn vùng phù hợp để duyệt.");
      return;
    }
    const reviewOverrideRegionIds = approval.approvedRegionIds.filter((id) => {
      const region = (approvalSource.regions ?? []).find(
        (candidate) => String(candidate.id) === String(id),
      );
      if (!region) return false;
      const reasons = effectiveReviewReasons(region, targetLanguage);
      return (
        reasons.length > 0 &&
        reasons.every((reason) => FORCEABLE_REVIEW_REASONS.has(reason))
      );
    });
    const reviewOverrideIdSet = new Set(
      reviewOverrideRegionIds.map((id) => String(id)),
    );
    // Keep forceable visual warnings active until the server proves that a
    // non-empty mask was committed. The regenerate endpoint then resolves
    // them atomically and retains the override audit in region.render.
    const metadataForRegenerate = reviewOverrideIdSet.size === 0
      ? approval.metadata
      : {
          ...approval.metadata,
          regions: (approval.metadata.regions ?? []).map((region) => {
            if (!reviewOverrideIdSet.has(String(region.id))) return region;
            const original = (approvalSource.regions ?? []).find(
              (candidate) => String(candidate.id) === String(region.id),
            );
            return original
              ? {
                  ...region,
                  processing_state: original.processing_state,
                  review_reasons: [...(original.review_reasons ?? [])],
                }
              : region;
          }),
        };

    setApprovalAction(actionKey);
    try {
      const result = await regenerate({
        provider,
        style,
        translateMissing: false,
        targetLanguage,
        metadataOverride: metadataForRegenerate,
        reviewOverrideRegionIds,
      });
      onPageBubblesChange(
        selectedPage.page,
        result.bubbles,
        result.artifacts.final_image_path,
        result.diagnostics,
      );

      if (result.metadataRefreshError) {
        toast.warning(
          "Trang đã render nhưng chưa thể xác nhận trạng thái review mới. Hãy tải lại metadata.",
        );
        return;
      }

      const approvedIds = new Set(
        approval.approvedRegionIds.map((id) => String(id)),
      );
      const remainingReviewRegions = (result.metadata?.regions ?? []).filter(
        (region) =>
          approvedIds.has(String(region.id)) &&
          needsReview(region, targetLanguage),
      );

      if (remainingReviewRegions.length > 0) {
        const remainingReasons = Array.from(new Set(
          remainingReviewRegions.flatMap((region) =>
            effectiveReviewReasons(region, targetLanguage),
          ),
        ));
        const reasonText = remainingReasons.length > 0
          ? remainingReasons.map(readableReason).join(" · ")
          : "Trạng thái review chưa có lý do";
        const hasMaskWarning = remainingReasons.some(
          (reason) => reason === "mask_incomplete" || reason === "mask_invalid",
        );
        toast.warning(
          `Vẫn cần review sau khi kiểm tra lại: ${reasonText}.` +
          (hasMaskWarning ? " Bấm “Xem mask” để đối chiếu vùng đã thử xóa." : ""),
        );
        return;
      }

      const approvedCount = approval.approvedRegionIds.length;
      toast.success(options?.successMessage ?? (
        approvedCount === 1
          ? "Đã duyệt vùng và render lại trang."
          : `Đã duyệt ${approvedCount} vùng nhận diện độ tin cậy thấp và render lại trang.`
      ));
      const warnings = result.warnings ?? [];
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setApprovalAction(null);
    }
  }

  async function handleApproveRegion(region: Region) {
    if (!metadata) return;
    if (
      translationInvalidForTarget(region, targetLanguage) &&
      !hasTranslation(region, targetLanguage)
    ) {
      toast.error("Nhập bản dịch trước khi duyệt vùng này.");
      return;
    }
    const reasons = effectiveReviewReasons(region, targetLanguage);
    let approvalMetadata = metadata;
    const actionKey = `region:${String(region.id)}`;
    if (reasons.includes("font_unavailable")) {
      const text = String(region.translations?.[targetLanguage] ?? "").trim();
      let continueToRender = false;
      setApprovalAction(actionKey);
      try {
        const match = await matchFont({
          text,
          role: region.type === "ambient" ? "narration" : "dialogue",
          current_font_id: region.render?.font_source === "settings"
            ? ""
            : String(region.render?.font_id ?? ""),
        });
        const recommended = match.fonts.find(
          (font) => font.id === match.recommended_font_id,
        );
        if (!recommended) {
          const missing = match.missing_glyphs.length > 0
            ? ` Font hiện tại thiếu ${readableGlyphs(match.missing_glyphs)}.`
            : "";
          toast.error(
            `Không tìm thấy font cục bộ nào render được toàn bộ câu này.${missing} ` +
            "Hãy đổi ký tự trang trí hoặc cài thêm font có đủ glyph.",
          );
          return;
        }

        const fontIssue = match.missing_glyphs.length > 0
          ? `Font hiện tại thiếu ${readableGlyphs(match.missing_glyphs)}.`
          : "Cảnh báo font cần được kiểm tra lại.";
        const otherReasons = reasons.filter((reason) => reason !== "font_unavailable");
        const otherWarning = otherReasons.length > 0
          ? ` Các cảnh báo khác cũng sẽ được duyệt: ${otherReasons.map(readableReason).join(" · ")}.`
          : "";
        const confirmed = window.confirm(
          `${fontIssue} ` +
          `Đổi riêng vùng này sang “${recommended.family} · ${recommended.style}” rồi render?` +
          otherWarning,
        );
        if (!confirmed) return;

        approvalMetadata = withRegionFontOverride(
          metadata,
          region.id,
          recommended.id,
          match.current_font_id,
          match.missing_glyphs,
        );
        continueToRender = true;
      } catch (exc) {
        toast.error(
          exc instanceof Error
            ? `Không thể tìm font thay thế: ${exc.message}`
            : `Không thể tìm font thay thế: ${String(exc)}`,
        );
        return;
      } finally {
        if (!continueToRender) {
          setApprovalAction(null);
        }
      }
    } else if (!isLowConfidenceOnlyReview(region, targetLanguage)) {
      const reasonText = reasons.length > 0
        ? reasons.map(readableReason).join(" · ")
        : "Trạng thái review chưa có lý do";
      const confirmed = window.confirm(
        `Vùng này vẫn còn cảnh báo: ${reasonText}. ` +
        "Duyệt sẽ xóa các nhãn review áp dụng cho ngôn ngữ hiện tại, lưu metadata và render lại trang. Tiếp tục?",
      );
      if (!confirmed) return;
    }
    await approveAndRender(
      [region.id],
      actionKey,
      approvalMetadata,
      reasons.length === 1 && reasons[0] === "font_unavailable"
        ? {
            retryWithoutApproval: true,
            successMessage: "Đã đổi font riêng cho vùng và render lại trang.",
          }
        : undefined,
    );
  }

  async function handleBatchApproveLowConfidence() {
    const count = lowConfidenceReviewIds.length;
    if (count === 0) return;
    const confirmed = window.confirm(
      `Duyệt ${count} vùng trên trang này? ` +
      "Chỉ các vùng có duy nhất cảnh báo “Độ tin cậy nhận diện vùng thấp” được duyệt; mọi cảnh báo khác được giữ nguyên.",
    );
    if (!confirmed) return;
    await approveAndRender(lowConfidenceReviewIds, "batch:low-confidence");
  }

  function handleViewMask(region: Region) {
    if (!localArtifacts.mask_debug_path) {
      toast.error("Trang này chưa có ảnh mask để xem. Hãy chạy lại pipeline trước.");
      return;
    }
    setPreviewKey("mask");
    setMaskFocusRegion(region.numeric_id ?? region.id);
    requestAnimationFrame(() => {
      previewPanelRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  }

  const previewOptions: PreviewOption[] = [
    {
      key: "final",
      label: "Final",
      path: localArtifacts.final_image_path ?? selectedPage.image_path ?? null,
      category: "output",
    },
    {
      key: "source",
      label: "Nguồn",
      path: localArtifacts.source_image_path ?? selectedPage.source_image_path ?? null,
      category: "input",
    },
    {
      key: "mask",
      label: "Mask xóa",
      path: localArtifacts.mask_debug_path,
      category: "intermediate",
    },
    {
      key: "clean",
      label: "Sau xóa",
      path: localArtifacts.clean_image_path,
      category: "intermediate",
    },
  ];
  const effectivePreviewKey = previewOptions.some(
    (option) => option.key === previewKey && Boolean(option.path),
  )
    ? previewKey
    : previewOptions.find((option) => Boolean(option.path))?.key ?? "final";
  const busy = saving || regenerating || approvalAction !== null || !metadata || hasJsonErrors;

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1.05fr)_minmax(360px,0.95fr)]">
      <div
        ref={previewPanelRef}
        className="flex min-h-0 flex-col border-b border-border lg:border-b-0 lg:border-r"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Bản dịch</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              Provider `{provider}` · Style `{style}` · Model `{modelName || "-"}`
            </p>
          </div>
          {effectivePreviewKey === "mask" ? (
            <p className="max-w-sm text-right text-xs leading-5 text-amber-700 dark:text-amber-300">
              {maskFocusRegion != null ? `Đang kiểm tra vùng #${maskFocusRegion}. ` : ""}
              Màu trắng là pixel hệ thống đã thử xóa; so với “Nguồn” và “Sau xóa”
              để thấy phần chữ còn sót hoặc nét vẽ bị ăn vào.
            </p>
          ) : (
            <p className="max-w-xs text-right text-xs text-muted-foreground">
              Lưu vào metadata rồi render lại để cập nhật ảnh final và export.
            </p>
          )}
        </div>

        <div className="min-h-0 flex-1 bg-muted/20">
          <PreviewTabs
            options={previewOptions}
            value={effectivePreviewKey}
            onValueChange={setPreviewKey}
            imageUrlFn={(path) => `${imageUrl(path)}&v=${artifactVersion}`}
            emptyMessage="Không có ảnh xem trước cho trang này."
          />
        </div>
      </div>

      <div className="flex min-h-0 flex-col bg-card/20">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Danh sách vùng chữ</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              {regions.length} vùng · hội thoại, chữ ngoài bóng và SFX.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="outline" onClick={() => void handleSave()} disabled={busy}>
              {saving ? "Đang lưu" : "Save translations"}
            </Button>
            <Button size="sm" onClick={() => void handleRegenerate(false)} disabled={busy}>
              {regenerating ? "Đang chạy" : "Render lại"}
            </Button>
            <Button size="sm" variant="secondary" onClick={() => void handleRegenerate(true)} disabled={busy}>
              {regenerating ? "Đang chạy" : "Dịch thiếu"}
            </Button>
          </div>
        </div>

        {selectedPage.diagnostics ? (
          <PageDiagnosticsSummary diagnostics={selectedPage.diagnostics} />
        ) : null}

        <ChapterGlossaryEditor
          folderPath={folderPath}
          sourceLanguage={sourceLanguage}
          targetLanguage={targetLanguage}
        />

        {status ? (
          <div className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{status}</div>
        ) : null}

        {regions.length > 0 ? (
          <div className="flex flex-wrap items-center gap-1.5 border-b border-border px-4 py-2" aria-label="Bộ lọc vùng chữ">
            <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              Lọc
            </span>
            {(Object.keys(REGION_FILTER_LABELS) as RegionFilter[]).map((filter) => (
              <Button
                key={filter}
                type="button"
                size="xs"
                variant={regionFilter === filter ? "secondary" : "ghost"}
                aria-pressed={regionFilter === filter}
                onClick={() => setRegionFilter(filter)}
                className="h-6 px-2 text-[11px]"
              >
                {REGION_FILTER_LABELS[filter]} {filterCounts[filter]}
              </Button>
            ))}
          </div>
        ) : null}

        {lowConfidenceReviewIds.length > 0 ? (
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2.5">
            <p className="text-xs leading-5 text-amber-800 dark:text-amber-300">
              Có {lowConfidenceReviewIds.length} vùng chỉ bị gắn “Độ tin cậy nhận diện vùng thấp”.
              Các cảnh báo an toàn khác không nằm trong batch này.
            </p>
            <Button
              type="button"
              size="sm"
              onClick={() => void handleBatchApproveLowConfidence()}
              disabled={busy}
            >
              {approvalAction === "batch:low-confidence"
                ? `Đang duyệt ${lowConfidenceReviewIds.length} vùng…`
                : "Duyệt tất cả & render"}
            </Button>
          </div>
        ) : null}

        {loadingMetadata ? (
          <WorkbenchMessage message="Đang tải metadata trang." />
        ) : error ? (
          <WorkbenchMessage message={error} tone="error" />
        ) : regions.length === 0 ? (
          <WorkbenchMessage message="Trang này chưa có vùng nào trong metadata." />
        ) : visibleRegions.length === 0 ? (
          <WorkbenchMessage message={`Không có vùng nào trong bộ lọc “${REGION_FILTER_LABELS[regionFilter]}”.`} />
        ) : (
          <div className="min-h-0 flex-1 overflow-auto p-4">
            <div className="space-y-4">
              {visibleRegions.map((region) => (
                <RegionCard
                  key={region.id}
                  region={region}
                  targetLanguage={targetLanguage}
                  onChange={(text) => updateRegionTranslation(region.id, targetLanguage, text)}
                  onViewMask={() => handleViewMask(region)}
                  maskAvailable={Boolean(localArtifacts.mask_debug_path)}
                  onApproveAndRender={() => void handleApproveRegion(region)}
                  approvalDisabled={busy}
                  approving={approvalAction === `region:${String(region.id)}`}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function PageDiagnosticsSummary({ diagnostics }: { diagnostics: PageDiagnostics }) {
  const { counts } = diagnostics;
  const errorCodes = diagnosticErrorCodes(diagnostics);
  const skipReasons = Object.entries(diagnostics.skip_reason_counts).filter(
    ([, count]) => count > 0,
  );
  const needsAttention = diagnostics.quality !== "ok";

  return (
    <div className="border-b border-border bg-muted/20 px-4 py-2.5">
      <div className="flex flex-wrap items-center gap-1.5">
        <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
          Kết quả trang
        </span>
        <Badge
          variant="outline"
          className={cn(
            "font-mono text-[10px]",
            needsAttention && "border-amber-500/50 text-amber-700 dark:text-amber-400",
          )}
        >
          {QUALITY_LABELS[diagnostics.quality] ?? diagnostics.quality}
        </Badge>
        <Badge variant="secondary" className="font-mono text-[10px]">
          {counts.translated} đã dịch · {counts.eligible} đủ điều kiện
        </Badge>
        <Badge variant="outline" className="font-mono text-[10px]">
          {counts.rendered} render
        </Badge>
        <Badge variant="outline" className="font-mono text-[10px]">
          {counts.preserved} giữ gốc
        </Badge>
        {counts.review > 0 ? (
          <Badge variant="destructive" className="font-mono text-[10px]">
            {counts.review} review
          </Badge>
        ) : null}
      </div>
      {skipReasons.length > 0 || errorCodes.length > 0 ? (
        <p className="mt-1.5 text-[11px] leading-5 text-muted-foreground">
          {skipReasons
            .map(([reason, count]) => `${SKIP_REASON_LABELS[reason] ?? reason}: ${count}`)
            .join(" · ")}
          {skipReasons.length > 0 && errorCodes.length > 0 ? " · " : ""}
          {errorCodes.length > 0 ? `Kiểm tra dịch: ${errorCodes.join(", ")}` : ""}
        </p>
      ) : null}
    </div>
  );
}

function RegionCard({
  region,
  targetLanguage,
  onChange,
  onViewMask,
  maskAvailable,
  onApproveAndRender,
  approvalDisabled,
  approving,
}: {
  region: Region;
  targetLanguage: string;
  onChange: (text: string) => void;
  onViewMask: () => void;
  maskAvailable: boolean;
  onApproveAndRender: () => void;
  approvalDisabled: boolean;
  approving: boolean;
}) {
  const text = String(region.translations?.[targetLanguage] ?? "");
  const label = region.numeric_id ?? region.id;
  const typeLabel = REGION_TYPE_LABELS[String(region.type ?? "")] ?? String(region.type ?? "Vùng chữ");
  const reviewReasons = effectiveReviewReasons(region, targetLanguage);
  const reviewRequired = needsReview(region, targetLanguage);
  const lowConfidenceOnly = isLowConfidenceOnlyReview(region, targetLanguage);
  const requiresTranslationBeforeApproval =
    translationInvalidForTarget(region, targetLanguage) &&
    !hasTranslation(region, targetLanguage);
  const translationDiagnostics = region.translation_diagnostics?.[targetLanguage];
  const diagnosticErrors = Array.isArray(translationDiagnostics?.errors)
    ? translationDiagnostics.errors
    : [];
  const renderStatus = String(region.render?.status ?? "");
  const forcedOverrideValue = region.render?.forced_review_override;
  const forcedOverride =
    forcedOverrideValue &&
    typeof forcedOverrideValue === "object" &&
    !Array.isArray(forcedOverrideValue)
      ? forcedOverrideValue as Record<string, unknown>
      : null;
  const forcedReviewReasons = Array.isArray(forcedOverride?.reasons)
    ? forcedOverride.reasons.filter(
        (reason): reason is string => typeof reason === "string",
      )
    : [];
  const forceRendered =
    forcedOverride?.inpaint_committed === true &&
    forcedOverride?.resolved === true &&
    region.render?.inpaint_committed === true &&
    renderStatus === "rendered";
  const fontUnavailable = reviewReasons.includes("font_unavailable");
  const hasMaskWarning = reviewReasons.some(
    (reason) => reason === "mask_incomplete" || reason === "mask_invalid",
  );
  const missingGlyphs = Array.isArray(region.render?.missing_glyphs)
    ? region.render.missing_glyphs.filter(
        (glyph): glyph is string => typeof glyph === "string" && glyph.length > 0,
      )
    : [];
  const fontFile = typeof region.render?.font_file === "string"
    ? region.render.font_file
    : null;
  const confidence =
    typeof region.confidence === "number"
      ? `${Math.round(region.confidence * 100)}%`
      : null;

  return (
    <section
      className={cn(
        "rounded-lg border bg-background/70 p-4",
        reviewRequired ? "border-amber-500/40" : "border-border",
      )}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">
          Vùng #{label}
        </span>
        <div className="flex flex-wrap items-center justify-end gap-1.5">
          <Badge variant="outline" className="font-mono text-[10px]">
            {typeLabel}
          </Badge>
          {confidence ? (
            <Badge variant="outline" className="font-mono text-[10px] text-muted-foreground">
              OCR {confidence}
            </Badge>
          ) : null}
          {hasTranslation(region, targetLanguage) ? (
            <Badge variant="secondary" className="font-mono text-[10px]">Đã dịch</Badge>
          ) : (
            <Badge variant="outline" className="font-mono text-[10px]">Chưa dịch</Badge>
          )}
          {reviewRequired ? (
            <Badge variant="destructive" className="font-mono text-[10px]">Cần review</Badge>
          ) : null}
          {forceRendered ? (
            <Badge variant="secondary" className="font-mono text-[10px]">
              Đã bỏ qua khi render
            </Badge>
          ) : null}
        </div>
      </div>

      {reviewReasons.length > 0 || translationDiagnostics || renderStatus ? (
        <div className="mb-3 rounded-md border border-border bg-muted/30 px-3 py-2 text-[11px] leading-5 text-muted-foreground">
          {reviewReasons.length > 0 ? (
            <p>
              <span className="font-medium text-foreground">Lý do review:</span>{" "}
              {reviewReasons.map(readableReason).join(" · ")}
            </p>
          ) : null}
          {translationDiagnostics ? (
            <p>
              <span className="font-medium text-foreground">Dịch:</span>{" "}
              {translationDiagnostics.status ?? "không rõ"}
              {translationDiagnostics.stage ? ` · lượt ${translationDiagnostics.stage}` : ""}
              {translationDiagnostics.attempts != null
                ? ` · ${translationDiagnostics.attempts} lần gọi`
                : ""}
              {translationDiagnostics.cache_hit ? " · từ cache" : ""}
              {diagnosticErrors.length > 0 ? ` · ${diagnosticErrors.join(", ")}` : ""}
            </p>
          ) : null}
          {renderStatus ? (
            <p>
              <span className="font-medium text-foreground">Render:</span>{" "}
              {readableReason(renderStatus)}
            </p>
          ) : null}
          {fontUnavailable && (fontFile || missingGlyphs.length > 0) ? (
            <p>
              <span className="font-medium text-foreground">Font:</span>{" "}
              {fontFile ?? "font hiện tại"}
              {missingGlyphs.length > 0
                ? ` thiếu ${readableGlyphs(missingGlyphs)}`
                : " không đủ glyph cho câu này"}
            </p>
          ) : null}
          {forceRendered ? (
            <p className="text-amber-700 dark:text-amber-300">
              <span className="font-medium">Cưỡng chế:</span>{" "}
              Đã render bằng mask dù còn cảnh báo
              {forcedReviewReasons.length > 0
                ? ` ${forcedReviewReasons.map(readableReason).join(" · ")}`
                : ""}
              . Cảnh báo được lưu trong lịch sử; vùng không còn chờ review.
            </p>
          ) : null}
        </div>
      ) : null}

      <div className="space-y-3">
        <div className="space-y-1">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">Nguồn</p>
          <p className="whitespace-pre-wrap text-sm leading-6 text-foreground">
            {region.source_text?.trim() || "-"}
          </p>
        </div>

        <div className="space-y-1">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
            {targetLanguage.toUpperCase()}
          </p>
          <Textarea
            aria-label={`Bản dịch cho vùng ${label}`}
            value={text}
            onChange={(event) => onChange(event.target.value)}
            disabled={approvalDisabled}
            rows={Math.max(3, text.split("\n").length)}
            className="min-h-24 resize-y bg-background text-sm leading-6"
          />
        </div>
      </div>

      {reviewRequired ? (
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-border pt-3">
          <p className="max-w-md text-[11px] leading-5 text-muted-foreground">
            {requiresTranslationBeforeApproval
              ? "Nhập bản dịch hợp lệ trước khi duyệt và render vùng này."
              : fontUnavailable
              ? "Hệ thống sẽ tìm font cục bộ có đủ glyph, đổi riêng vùng này rồi render lại."
              : forceRendered
              ? "Vùng đã được render bằng chế độ bỏ qua cảnh báo; mở mask để kiểm tra phần xóa trước khi duyệt hẳn."
              : lowConfidenceOnly
              ? "Bạn có thể duyệt trực tiếp nếu vùng nhận diện và nội dung OCR đã đúng."
              : "Duyệt thủ công sẽ xóa các cảnh báo hiện tại; pipeline vẫn kiểm tra lại khi render."}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {hasMaskWarning ? (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={onViewMask}
                disabled={!maskAvailable}
                title={maskAvailable ? "Xem mask xóa chữ của toàn trang" : "Chưa có ảnh mask"}
              >
                {maskAvailable ? "Xem mask" : "Chưa có ảnh mask"}
              </Button>
            ) : null}
            <Button
              type="button"
              size="sm"
              variant={lowConfidenceOnly ? "default" : "outline"}
              onClick={onApproveAndRender}
              disabled={approvalDisabled || requiresTranslationBeforeApproval}
              aria-label={`Duyệt và render vùng ${label}`}
            >
              {approving
                ? "Đang duyệt & render…"
                : fontUnavailable
                ? "Đổi font & render"
                : "Duyệt & render"}
            </Button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
