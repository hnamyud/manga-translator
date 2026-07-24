"use client";

import { useMemo, useState } from "react";
import { toast } from "sonner";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import {
  imageUrl,
  PageArtifacts,
  PageDiagnostics,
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
import { ChapterGlossaryEditor } from "@/components/chapter-glossary-editor";
import { cn } from "@/lib/utils";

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
  missing_text_boxes: "Không tìm thấy hộp chữ",
  bubble_unverified: "Biên bóng thoại chưa được xác minh",
  fallback_only: "Chỉ detector dự phòng nhận ra",
  fallback_detection: "Chỉ detector dự phòng nhận ra",
  class_conflict: "Các detector phân loại khác nhau",
  ambient_sfx_ambiguous: "Chưa chắc là chữ ngoài bóng hay SFX",
  ambiguous_owner: "Chưa xác định vùng chữ thuộc bóng nào",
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
  "low_confidence",
  "fallback_detection",
  "bubble_unverified",
  "mask_incomplete",
  "mask_invalid",
  "font_unavailable",
  "layout_unfit",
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

function translationInvalidForTarget(region: Region, targetLanguage: string): boolean {
  const diagnostics = region.translation_diagnostics ?? {};
  const targetDiagnostics = diagnostics[targetLanguage];
  if (targetDiagnostics) {
    return targetDiagnostics.status === "translation_invalid";
  }
  const hasScopedInvalid = Object.values(diagnostics).some(
    (item) => item?.status === "translation_invalid",
  );
  return Boolean(region.review_reasons?.includes("translation_invalid")) && !hasScopedInvalid;
}

function effectiveReviewReasons(region: Region, targetLanguage: string): string[] {
  const reasons = new Set(region.review_reasons ?? []);
  if (
    reasons.has("translation_invalid") &&
    !translationInvalidForTarget(region, targetLanguage)
  ) {
    reasons.delete("translation_invalid");
  }
  return [...reasons];
}

function needsReview(region: Region, targetLanguage: string): boolean {
  const reasons = effectiveReviewReasons(region, targetLanguage);
  return (
    reasons.length > 0 ||
    (region.processing_state === "review" && !(region.review_reasons?.length ?? 0))
  );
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

  const previewPath = localArtifacts.final_image_path ?? selectedPage.image_path ?? null;
  const busy = saving || regenerating || !metadata || hasJsonErrors;

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1.05fr)_minmax(360px,0.95fr)]">
      <div className="flex min-h-0 flex-col border-b border-border lg:border-b-0 lg:border-r">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Bản dịch</h2>
            <p className="mt-1 text-xs text-muted-foreground">
              Provider `{provider}` · Style `{style}` · Model `{modelName || "-"}`
            </p>
          </div>
          <p className="max-w-xs text-right text-xs text-muted-foreground">
            Lưu vào metadata rồi render lại để cập nhật ảnh final và export.
          </p>
        </div>

        <div className="flex min-h-0 flex-1 items-center justify-center bg-muted/20 p-4">
          {previewPath ? (
            <img
              src={imageUrl(previewPath)}
              alt={`Trang ${selectedPage.page}`}
              className="max-h-full w-full rounded border border-border bg-background object-contain"
            />
          ) : (
            <WorkbenchMessage message="Không có ảnh final cho trang này." />
          )}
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
}: {
  region: Region;
  targetLanguage: string;
  onChange: (text: string) => void;
}) {
  const text = String(region.translations?.[targetLanguage] ?? "");
  const label = region.numeric_id ?? region.id;
  const typeLabel = REGION_TYPE_LABELS[String(region.type ?? "")] ?? String(region.type ?? "Vùng chữ");
  const reviewReasons = effectiveReviewReasons(region, targetLanguage);
  const translationDiagnostics = region.translation_diagnostics?.[targetLanguage];
  const diagnosticErrors = Array.isArray(translationDiagnostics?.errors)
    ? translationDiagnostics.errors
    : [];
  const renderStatus = String(region.render?.status ?? "");
  const confidence =
    typeof region.confidence === "number"
      ? `${Math.round(region.confidence * 100)}%`
      : null;

  return (
    <section
      className={cn(
        "rounded-lg border bg-background/70 p-4",
        needsReview(region, targetLanguage) ? "border-amber-500/40" : "border-border",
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
          {needsReview(region, targetLanguage) ? (
            <Badge variant="destructive" className="font-mono text-[10px]">Cần review</Badge>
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
            rows={Math.max(3, text.split("\n").length)}
            className="min-h-24 resize-y bg-background text-sm leading-6"
          />
        </div>
      </div>
    </section>
  );
}
