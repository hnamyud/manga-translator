"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Redo2, Undo2 } from "lucide-react";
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
  retranslateRegion,
  ReviewQueueItem,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { WorkbenchSplit } from "@/components/workbench-split";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { PreviewTabs, PreviewOption } from "@/components/ui/preview-tabs";
import { toggleArtworkHidden, useArtworkHidden } from "@/lib/artwork-visibility";
import { ChapterGlossaryEditor } from "@/components/chapter-glossary-editor";
import { RegionCard } from "@/components/region-card";
import { ReviewQueuePanel } from "@/components/review-queue-panel";
import { cn } from "@/lib/utils";
import {
  approveReviewRegionsForTarget,
  effectiveReviewReasons,
  hasRenderInputs,
  isLowConfidenceOnlyReview,
  lowConfidenceOnlyRegionIds,
  needsReview,
  translationInvalidForTarget,
} from "@/lib/review-approval";
import {
  hasTranslation,
  isTranslationEligible,
  matchesFilter,
  qualityLabel,
  readableGlyphs,
  readableReason,
  regionFilterLabel,
  RegionFilter,
  skipReasonLabel,
  withRegionFontOverride,
} from "@/lib/translate-review";
import { useI18n } from "@/components/i18n-provider";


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

function diagnosticErrorCodes(diagnostics: PageDiagnostics): string[] {
  const codes = diagnostics.validation.error_codes;
  return Array.isArray(codes) ? codes : Object.keys(codes);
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
  const { t } = useI18n();
  const [queueOpen, setQueueOpen] = useState(false);
  const [queueRefresh, setQueueRefresh] = useState(0);
  const [focusedRegionId, setFocusedRegionId] = useState<string | null>(null);
  const [queueItems, setQueueItems] = useState<ReviewQueueItem[]>([]);

  function handleJumpToItem(item: ReviewQueueItem) {
    const matchIdx = pages.findIndex((p) => p.page_id === item.page_id);
    const targetIdx = matchIdx >= 0 ? matchIdx : item.page_index;
    if (targetIdx >= 0 && targetIdx < pages.length && targetIdx !== selectedPageIndex) {
      onSelectPage(targetIdx);
    }
    setFocusedRegionId(item.region_id);
  }

  return (
    <div className="flex h-full min-h-0 flex-1 overflow-hidden">
      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <StageWorkbench
          title={t("translate.title")}
          description={t("translate.description")}
          folderPath={folderPath}
          targetLanguage={targetLanguage}
          selectedPage={selectedPage}
          pages={pages}
          selectedPageIndex={selectedPageIndex}
          onSelectPage={onSelectPage}
          headerActions={
            <Button
              type="button"
              size="sm"
              variant={queueOpen ? "secondary" : "outline"}
              onClick={() => setQueueOpen((v) => !v)}
            >
              <AlertTriangle className="size-3.5 text-amber-600 dark:text-amber-400" />
              {t("reviewQueue.button")}
            </Button>
          }
          loadingMessage={t("translate.loading")}
          emptyArtifactMessage={t("translate.emptyArtifact")}
        >
          {({ artifacts }) => {
            return (
              <TranslateWorkbenchBody
                key={`${folderPath.trim()}|${selectedPage!.page_id}|${targetLanguage}`}
                selectedPage={selectedPage!}
                artifacts={artifacts}
                folderPath={folderPath.trim()}
                pageId={selectedPage!.page_id!}
                provider={provider}
                style={style}
                sourceLanguage={sourceLanguage}
                targetLanguage={targetLanguage}
                modelName={modelName}
                onPageBubblesChange={onPageBubblesChange}
                focusedRegionId={focusedRegionId}
                onFocusRegionChange={setFocusedRegionId}
                queueItems={queueItems}
                onJumpToQueueItem={handleJumpToItem}
                onReviewDataChanged={() => setQueueRefresh((c) => c + 1)}
              />
            );
          }}
        </StageWorkbench>
      </div>
      {queueOpen ? (
        <ReviewQueuePanel
          folderPath={folderPath}
          targetLanguage={targetLanguage}
          activeRegionId={focusedRegionId}
          refreshToken={queueRefresh}
          onJumpToRegion={handleJumpToItem}
          onClose={() => setQueueOpen(false)}
          onQueueLoaded={(data) => setQueueItems(data.items)}
        />
      ) : null}
    </div>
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
  focusedRegionId = null,
  onFocusRegionChange,
  queueItems = [],
  onJumpToQueueItem,
  onReviewDataChanged,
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
  focusedRegionId?: string | null;
  onFocusRegionChange?: (id: string | null) => void;
  queueItems?: ReviewQueueItem[];
  onJumpToQueueItem?: (item: ReviewQueueItem) => void;
  onReviewDataChanged?: () => void;
}) {
  const { locale, t } = useI18n();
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
    replaceMetadataSnapshot,
    undo,
    redo,
    canUndo,
    canRedo,
    saveMetadata,
    regenerate,
  } = editor;
  const [regionFilter, setRegionFilter] = useState<RegionFilter>("all");
  const [approvalAction, setApprovalAction] = useState<string | null>(null);
  const [retranslatingId, setRetranslatingId] = useState<string | null>(null);
  const [previewKey, setPreviewKey] = useState("final");
  const textareaRefs = useRef<Record<string, HTMLTextAreaElement | null>>({});
  const artworkHidden = useArtworkHidden();
  const [landscape, setLandscape] = useState(false);
  const [split, setSplit] = useState(0.66);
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
      toast.success(t("translate.saved"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function handleRegenerate(translateMissing: boolean) {
    if (!selectedPage) return;
    try {
      const reviewOverrideRegionIds = translateMissing ? undefined : (metadata?.regions ?? [])
        .filter((region) =>
          hasRenderInputs(region, targetLanguage) &&
          (
            needsReview(region, targetLanguage) ||
            (region.translation_diagnostics?.[targetLanguage]?.errors ?? []).some(
              (error) => String(error).startsWith("semantic_qa_"),
            )
          ),
        )
        .map((region) => region.id);
      const result = await regenerate({
        provider, style, translateMissing, targetLanguage, reviewOverrideRegionIds,
      });
      onPageBubblesChange(
        selectedPage.page,
        result.bubbles,
        result.artifacts.final_image_path,
        result.diagnostics,
      );
      const warnings = result.warnings ?? [];
      if (result.metadataRefreshError || !result.metadata) {
        toast.warning(t("translate.reviewRefreshFailed"));
        return;
      }
      const renderCandidates = (result.metadata.regions ?? []).filter((region) =>
        hasRenderInputs(region, targetLanguage),
      );
      const notRendered = renderCandidates.filter((region) =>
        region.render?.status !== "rendered",
      );
      const renderedCount = renderCandidates.length - notRendered.length;
      if (renderedCount > 0) {
        setPreviewKey("final");
      }
      if (notRendered.length > 0 && renderedCount === 0) {
        const reasons = Array.from(new Set(notRendered.map((region) =>
          readableReason(
            String(region.render?.reject_reason ?? region.render?.status ?? "render_failed"),
            locale,
          ),
        ))).join(" · ");
        toast.warning(t("translate.applyNotRendered", {
          count: notRendered.length,
          reasons: reasons || readableReason("render_failed", locale),
        }));
        if (warnings.length > 0) toast.warning(warnings.join(" "));
      } else if (notRendered.length > 0) {
        toast.warning(t("translate.renderPartial", { count: notRendered.length }));
        if (warnings.length > 0) toast.warning(warnings.join(" "));
      } else if (renderCandidates.length === 0) {
        toast.warning(t("translate.renderNone"));
      } else if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      } else {
        toast.success(translateMissing ? t("translate.translatedAndRendered") : t("translate.rendered"));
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
      toast.info(t("translate.noEligibleReview"));
      return;
    }
    const reviewOverrideRegionIds = approval.approvedRegionIds.filter((id) => {
      const region = (approvalSource.regions ?? []).find(
        (candidate) => String(candidate.id) === String(id),
      );
      if (!region) return false;
      return hasRenderInputs(region, targetLanguage);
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
        toast.warning(t("translate.reviewRefreshFailed"));
        return;
      }

      const approvedIds = new Set(
        approval.approvedRegionIds.map((id) => String(id)),
      );
      const approvedRegions = (result.metadata?.regions ?? []).filter(
        (region) => approvedIds.has(String(region.id)),
      );
      if (approvedRegions.some((region) => region.render?.status === "rendered")) {
        setPreviewKey("final");
      }
      const notRendered = approvedRegions.filter(
        (region) => region.render?.status !== "rendered",
      );
      if (approvedRegions.length !== approvedIds.size || notRendered.length > 0) {
        const reasons = Array.from(new Set(notRendered.map((region) =>
          readableReason(
            String(region.render?.reject_reason ?? region.render?.status ?? "render_failed"),
            locale,
          ),
        ))).join(" · ");
        toast.warning(t("translate.applyNotRendered", {
          count: approvedIds.size - approvedRegions.length + notRendered.length,
          reasons: reasons || readableReason("render_failed", locale),
        }));
        return;
      }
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
          ? remainingReasons.map((reason) => readableReason(reason, locale)).join(" · ")
          : t("translate.reviewWithoutReason");
        const hasMaskWarning = remainingReasons.some(
          (reason) => reason === "mask_incomplete" || reason === "mask_invalid",
        );
        toast.warning(
          t("translate.stillNeedsReview", { reasons: reasonText }) +
          (hasMaskWarning ? t("translate.inspectMaskAction") : ""),
        );
        return;
      }

      const approvedCount = approval.approvedRegionIds.length;
      toast.success(options?.successMessage ?? (
        approvedCount === 1
          ? t("translate.approvedOne")
          : t("translate.approvedMany", { count: approvedCount })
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
      toast.error(t("translate.enterBeforeApprove"));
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
            ? ` ${t("translate.currentFontMissing", { glyphs: readableGlyphs(match.missing_glyphs, locale) })}`
            : "";
          toast.error(t("translate.noLocalFont", { missing }));
          return;
        }

        const fontIssue = match.missing_glyphs.length > 0
          ? t("translate.currentFontMissing", { glyphs: readableGlyphs(match.missing_glyphs, locale) })
          : t("translate.fontNeedsReview");
        const otherReasons = reasons.filter((reason) => reason !== "font_unavailable");
        const otherWarning = otherReasons.length > 0
          ? t("translate.otherWarnings", {
              reasons: otherReasons.map((reason) => readableReason(reason, locale)).join(" · "),
            })
          : "";
        const confirmed = window.confirm(
          t("translate.changeFontConfirm", {
            issue: fontIssue,
            family: recommended.family,
            style: recommended.style,
            other: otherWarning,
          }),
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
          t("translate.fontMatchFailed", {
            error: exc instanceof Error ? exc.message : String(exc),
          }),
        );
        return;
      } finally {
        if (!continueToRender) {
          setApprovalAction(null);
        }
      }
    } else if (!isLowConfidenceOnlyReview(region, targetLanguage)) {
      const reasonText = reasons.length > 0
        ? reasons.map((reason) => readableReason(reason, locale)).join(" · ")
        : t("translate.reviewWithoutReason");
      const confirmed = window.confirm(
        t("translate.regionWarningConfirm", { reasons: reasonText }),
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
            successMessage: t("translate.fontChanged"),
          }
        : undefined,
    );
  }

  async function handleBatchApproveLowConfidence() {
    const count = lowConfidenceReviewIds.length;
    if (count === 0) return;
    const confirmed = window.confirm(t("translate.batchApproveConfirm", { count }));
    if (!confirmed) return;
    await approveAndRender(lowConfidenceReviewIds, "batch:low-confidence");
  }

  function handleViewMask(region: Region) {
    if (!localArtifacts.mask_debug_path) {
      toast.error(t("translate.noMaskImage"));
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
      label: t("preview.source"),
      path: localArtifacts.source_image_path ?? selectedPage.source_image_path ?? null,
      category: "input",
    },
    {
      key: "mask",
      label: t("preview.mask"),
      path: localArtifacts.mask_debug_path,
      category: "intermediate",
    },
    {
      key: "clean",
      label: t("preview.clean"),
      path: localArtifacts.clean_image_path,
      category: "intermediate",
    },
  ];
  const effectivePreviewKey = previewOptions.some(
    (option) => option.key === previewKey && Boolean(option.path),
  )
    ? previewKey
    : previewOptions.find((option) => Boolean(option.path))?.key ?? "final";
  const busy = saving || regenerating || approvalAction !== null || retranslatingId !== null || !metadata || hasJsonErrors;

  useEffect(() => {
    if (!focusedRegionId || loadingMetadata) return;
    if (regions.some((r) => String(r.id) === focusedRegionId)) {
      const id = requestAnimationFrame(() => {
        if (regionFilter !== "all" && !visibleRegions.some((r) => String(r.id) === focusedRegionId)) {
          setRegionFilter("all");
        }
        document.getElementById(`region-card-${focusedRegionId}`)?.scrollIntoView({
          behavior: "smooth",
          block: "center",
        });
      });
      return () => cancelAnimationFrame(id);
    }
  }, [focusedRegionId, loadingMetadata, regions, regionFilter, visibleRegions]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || target?.isContentEditable) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
        return;
      }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
        return;
      }
      const key = e.key.toLowerCase();
      if ((key === "j" || key === "k") && queueItems.length > 0 && onJumpToQueueItem) {
        e.preventDefault();
        const curIdx = queueItems.findIndex((i) => i.region_id === focusedRegionId);
        const delta = key === "j" ? 1 : -1;
        const nextIdx = curIdx < 0 ? 0 : (curIdx + delta + queueItems.length) % queueItems.length;
        onJumpToQueueItem(queueItems[nextIdx]);
      } else if (key === "enter" && focusedRegionId && textareaRefs.current[focusedRegionId]) {
        e.preventDefault();
        textareaRefs.current[focusedRegionId]?.focus();
      } else if (key === "a" && focusedRegionId && !busy) {
        const reg = regions.find((r) => String(r.id) === focusedRegionId);
        if (reg && needsReview(reg, targetLanguage) && hasRenderInputs(reg, targetLanguage)) {
          e.preventDefault();
          void handleApproveRegion(reg);
        }
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  async function handleRetranslateRegion(region: Region, instruction: string) {
    setRetranslatingId(String(region.id));
    try {
      const result = await retranslateRegion({
        folder_path: folderPath,
        page_id: pageId,
        region_id: String(region.id),
        instruction,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        style,
        provider,
      });
      replaceMetadataSnapshot(result.metadata);
      toast.success(t("retranslate.done"));
      onReviewDataChanged?.();
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setRetranslatingId(null);
    }
  }

  return (
    <WorkbenchSplit
      landscape={landscape}
      split={split}
      onSplitChange={setSplit}
      preview={
        <div ref={previewPanelRef} className="flex min-h-0 flex-1 flex-col overflow-hidden">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border bg-card px-4 py-3">
            <div>
              <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">{t("translate.panel")}</h2>
              <p className="mt-1 text-xs text-muted-foreground">
                Provider `{provider}` · Style `{style}` · Model `{modelName || "-"}`
              </p>
            </div>
            <div className="flex flex-wrap items-center justify-end gap-3">
              {effectivePreviewKey === "mask" ? (
                <p className="max-w-sm text-right text-xs leading-5 text-amber-700 dark:text-amber-300">
                  {maskFocusRegion != null ? t("translate.maskFocus", { id: maskFocusRegion }) : ""}
                  {t("translate.maskHint")}
                </p>
              ) : (
                <p className="max-w-xs text-right text-xs text-muted-foreground">
                  {t("translate.saveHint")}
                </p>
              )}
              <Button
                type="button"
                size="sm"
                variant="outline"
                aria-pressed={artworkHidden}
                onClick={toggleArtworkHidden}
              >
                {t(artworkHidden ? "preview.showArtwork" : "preview.hideArtwork")}
              </Button>
            </div>
          </div>

          <div className="min-h-0 flex-1">
            <PreviewTabs
              options={previewOptions}
              value={effectivePreviewKey}
              onValueChange={setPreviewKey}
              imageUrlFn={(path) => `${imageUrl(path)}&v=${artifactVersion}`}
              emptyMessage={t("translate.previewEmpty")}
              onAspectChange={(ratio) => setLandscape(ratio > 1)}
            />
          </div>
        </div>
      }
      inspector={
        <>
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">{t("translate.regions")}</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              {t("translate.regionSummary", { count: regions.length })}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button type="button" size="icon-sm" variant="ghost" onClick={undo} disabled={!canUndo || busy} aria-label={t("common.undo")} title={t("common.undo")}><Undo2 className="size-3.5" /></Button>
            <Button type="button" size="icon-sm" variant="ghost" onClick={redo} disabled={!canRedo || busy} aria-label={t("common.redo")} title={t("common.redo")}><Redo2 className="size-3.5" /></Button>
            <Button size="sm" variant="outline" onClick={() => void handleSave()} disabled={busy}>
              {saving ? t("common.saving") : t("translate.save")}
            </Button>
            <Button size="sm" onClick={() => void handleRegenerate(false)} disabled={busy}>
              {regenerating ? t("common.loading") : t("translate.render")}
            </Button>
            <Button size="sm" variant="secondary" onClick={() => void handleRegenerate(true)} disabled={busy}>
              {regenerating ? t("common.loading") : t("translate.translateMissing")}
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
          <div className="flex flex-wrap items-center gap-1.5 border-b border-border px-4 py-2" aria-label={t("translate.filter")}>
            <span className="mr-1 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {t("translate.filterLabel")}
            </span>
            {(["all", "review", "untranslated", "translated", "sfx"] as RegionFilter[]).map((filter) => (
              <Button
                key={filter}
                type="button"
                size="xs"
                variant={regionFilter === filter ? "secondary" : "ghost"}
                aria-pressed={regionFilter === filter}
                onClick={() => setRegionFilter(filter)}
                className="h-6 px-2 text-[11px]"
              >
                {regionFilterLabel(filter, locale)} {filterCounts[filter]}
              </Button>
            ))}
          </div>
        ) : null}

        {lowConfidenceReviewIds.length > 0 ? (
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-amber-500/30 bg-amber-500/10 px-4 py-2.5">
            <p className="text-xs leading-5 text-amber-800 dark:text-amber-300">
              {t("translate.lowConfidenceBatch", { count: lowConfidenceReviewIds.length })}
            </p>
            <Button
              type="button"
              size="sm"
              onClick={() => void handleBatchApproveLowConfidence()}
              disabled={busy}
            >
              {approvalAction === "batch:low-confidence"
                ? t("translate.approvingBatch", { count: lowConfidenceReviewIds.length })
                : t("translate.approveAll")}
            </Button>
          </div>
        ) : null}

        {loadingMetadata ? (
          <WorkbenchMessage message={t("translate.loadingMetadata")} />
        ) : error ? (
          <WorkbenchMessage message={error} tone="error" />
        ) : regions.length === 0 ? (
          <WorkbenchMessage message={t("translate.noRegions")} />
        ) : visibleRegions.length === 0 ? (
          <WorkbenchMessage message={t("translate.emptyFilter", { filter: regionFilterLabel(regionFilter, locale) })} />
        ) : (
          <div className="min-h-0 flex-1 overflow-auto p-4">
            <div className="space-y-4">
              {visibleRegions.map((region) => (
                <RegionCard
                  key={region.id}
                  region={region}
                  targetLanguage={targetLanguage}
                  onChange={(text) => {
                    onFocusRegionChange?.(String(region.id));
                    updateRegionTranslation(region.id, targetLanguage, text);
                  }}
                  onViewMask={() => handleViewMask(region)}
                  maskAvailable={Boolean(localArtifacts.mask_debug_path)}
                  onApproveAndRender={() => void handleApproveRegion(region).then(() => onReviewDataChanged?.())}
                  approvalDisabled={busy}
                  approving={approvalAction === `region:${String(region.id)}`}
                  onRetranslate={(instruction) => handleRetranslateRegion(region, instruction)}
                  retranslating={retranslatingId === String(region.id)}
                  highlighted={focusedRegionId === String(region.id)}
                  textareaRef={(el) => { textareaRefs.current[String(region.id)] = el; }}
                />
              ))}
            </div>
          </div>
        )}
        </>
      }
    />
  );
}

function PageDiagnosticsSummary({ diagnostics }: { diagnostics: PageDiagnostics }) {
  const { locale, t } = useI18n();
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
          {t("translate.pageResult")}
        </span>
        <Badge
          variant="outline"
          className={cn(
            "font-mono text-[10px]",
            needsAttention && "border-amber-500/50 text-amber-700 dark:text-amber-400",
          )}
        >
          {qualityLabel(diagnostics.quality, locale)}
        </Badge>
        <Badge variant="secondary" className="font-mono text-[10px]">
          {t("translate.translatedSummary", { translated: counts.translated, eligible: counts.eligible })}
        </Badge>
        <Badge variant="outline" className="font-mono text-[10px]">
          {t("translate.renderedSummary", { count: counts.rendered })}
        </Badge>
        <Badge variant="outline" className="font-mono text-[10px]">
          {t("translate.preservedSummary", { count: counts.preserved })}
        </Badge>
        {counts.review > 0 ? (
          <Badge variant="destructive" className="font-mono text-[10px]">
            {t("translate.reviewSummary", { count: counts.review })}
          </Badge>
        ) : null}
      </div>
      {skipReasons.length > 0 || errorCodes.length > 0 ? (
        <p className="mt-1.5 text-[11px] leading-5 text-muted-foreground">
          {skipReasons
            .map(([reason, count]) => `${skipReasonLabel(reason, locale)}: ${count}`)
            .join(" · ")}
          {skipReasons.length > 0 && errorCodes.length > 0 ? " · " : ""}
          {errorCodes.length > 0 ? t("translate.validation", { codes: errorCodes.join(", ") }) : ""}
        </p>
      ) : null}
    </div>
  );
}
