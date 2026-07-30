"use client";

import { Region } from "@/lib/api-client";
import {
  effectiveReviewReasons,
  isLowConfidenceOnlyReview,
  needsReview,
  translationInvalidForTarget,
} from "@/lib/review-approval";
import {
  hasTranslation,
  readableGlyphs,
  readableReason,
  REGION_TYPE_LABELS,
} from "@/lib/translate-review";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

export function RegionCard({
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
