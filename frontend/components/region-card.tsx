"use client";

import { useState } from "react";
import { Sparkles } from "lucide-react";
import { Region } from "@/lib/api-client";
import {
  effectiveReviewReasons,
  hasRenderInputs,
  isLowConfidenceOnlyReview,
  needsReview,
} from "@/lib/review-approval";
import {
  hasTranslation,
  readableGlyphs,
  readableReason,
  regionTypeLabel,
} from "@/lib/translate-review";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useI18n } from "@/components/i18n-provider";

const PRESET_KEYS = [
  "retranslate.presetShorter",
  "retranslate.presetCasual",
  "retranslate.presetFormal",
  "retranslate.presetNatural",
] as const;

export function RegionCard({
  region,
  targetLanguage,
  onChange,
  onViewMask,
  maskAvailable,
  onApproveAndRender,
  approvalDisabled,
  approving,
  onRetranslate,
  retranslating = false,
  highlighted = false,
  textareaRef,
}: {
  region: Region;
  targetLanguage: string;
  onChange: (text: string) => void;
  onViewMask: () => void;
  maskAvailable: boolean;
  onApproveAndRender: () => void;
  approvalDisabled: boolean;
  approving: boolean;
  onRetranslate?: (instruction: string) => Promise<void>;
  retranslating?: boolean;
  highlighted?: boolean;
  textareaRef?: (el: HTMLTextAreaElement | null) => void;
}) {
  const { locale, t } = useI18n();
  const [retranslateOpen, setRetranslateOpen] = useState(false);
  const [instruction, setInstruction] = useState("");
  const text = String(region.translations?.[targetLanguage] ?? "");
  const label = region.numeric_id ?? region.id;
  const typeLabel = regionTypeLabel(String(region.type ?? ""), locale) || t("regionCard.textRegion");
  const reviewReasons = effectiveReviewReasons(region, targetLanguage);
  const reviewRequired = needsReview(region, targetLanguage);
  const lowConfidenceOnly = isLowConfidenceOnlyReview(region, targetLanguage);
  const requiresTranslationBeforeApproval = !hasTranslation(region, targetLanguage);
  const missingRenderGeometry =
    region.type === "sfx" ||
    !Array.isArray(region.text_boxes) || region.text_boxes.length === 0 ||
    !region.source_text?.trim();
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
  const canRetranslate = Boolean(onRetranslate && region.source_text?.trim());

  async function runRetranslate(customInstruction: string) {
    if (!onRetranslate) return;
    await onRetranslate(customInstruction);
    setRetranslateOpen(false);
  }

  return (
    <section
      id={`region-card-${String(region.id)}`}
      className={cn(
        "rounded-lg border bg-background/70 p-4 transition-shadow",
        reviewRequired ? "border-amber-500/40" : "border-border",
        highlighted && "ring-2 ring-primary",
      )}
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <span className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">
          {t("regionCard.region", { id: label })}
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
            <Badge variant="secondary" className="font-mono text-[10px]">{t("regionCard.translated")}</Badge>
          ) : (
            <Badge variant="outline" className="font-mono text-[10px]">{t("regionCard.untranslated")}</Badge>
          )}
          {reviewRequired ? (
            <Badge variant="destructive" className="font-mono text-[10px]">{t("regionCard.needsReview")}</Badge>
          ) : null}
          {forceRendered ? (
            <Badge variant="secondary" className="font-mono text-[10px]">
              {t("regionCard.forceRendered")}
            </Badge>
          ) : null}
        </div>
      </div>

      {reviewReasons.length > 0 || translationDiagnostics || renderStatus ? (
        <div className="mb-3 rounded-md border border-border bg-muted/30 px-3 py-2 text-[11px] leading-5 text-muted-foreground">
          {reviewReasons.length > 0 ? (
            <p>
              <span className="font-medium text-foreground">{t("regionCard.reviewReasons")}</span>{" "}
              {reviewReasons.map((reason) => readableReason(reason, locale)).join(" · ")}
            </p>
          ) : null}
          {translationDiagnostics ? (
            <p>
              <span className="font-medium text-foreground">{t("regionCard.translation")}</span>{" "}
              {translationDiagnostics.status ?? t("regionCard.unknown")}
              {translationDiagnostics.stage ? t("regionCard.stage", { stage: translationDiagnostics.stage }) : ""}
              {translationDiagnostics.attempts != null
                ? t("regionCard.attempts", { count: translationDiagnostics.attempts })
                : ""}
              {translationDiagnostics.cache_hit ? t("regionCard.fromCache") : ""}
              {diagnosticErrors.length > 0 ? ` · ${diagnosticErrors.join(", ")}` : ""}
            </p>
          ) : null}
          {renderStatus ? (
            <p>
              <span className="font-medium text-foreground">Render:</span>{" "}
              {readableReason(renderStatus, locale)}
            </p>
          ) : null}
          {fontUnavailable && (fontFile || missingGlyphs.length > 0) ? (
            <p>
              <span className="font-medium text-foreground">Font:</span>{" "}
              {fontFile ?? t("regionCard.currentFont")}
              {missingGlyphs.length > 0
                ? t("regionCard.missingGlyphs", { glyphs: readableGlyphs(missingGlyphs, locale) })
                : t("regionCard.insufficientGlyphs")}
            </p>
          ) : null}
          {forceRendered ? (
            <p className="text-amber-700 dark:text-amber-300">
              <span className="font-medium">{t("regionCard.override")}</span>{" "}
              {t("regionCard.overrideDetail", { reasons: forcedReviewReasons.map((reason) => readableReason(reason, locale)).join(" · ") })}
            </p>
          ) : null}
        </div>
      ) : null}

      <div className="space-y-3">
        <div className="space-y-1">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">{t("regionCard.source")}</p>
          <p className="whitespace-pre-wrap text-sm leading-6 text-foreground">
            {region.source_text?.trim() || "-"}
          </p>
        </div>

        <div className="space-y-1">
          <div className="flex items-center justify-between gap-2">
            <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">
              {targetLanguage.toUpperCase()}
            </p>
            {canRetranslate ? (
              <Button
                type="button"
                size="xs"
                variant="ghost"
                disabled={approvalDisabled || retranslating}
                onClick={() => setRetranslateOpen((v) => !v)}
                className="h-6 gap-1 px-2 text-[11px]"
              >
                <Sparkles className="size-3" />
                {retranslating ? t("retranslate.running") : t("retranslate.button")}
              </Button>
            ) : null}
          </div>
          {retranslateOpen && canRetranslate ? (
            <div className="space-y-2 rounded-md border border-border bg-muted/40 p-2.5">
              <div className="flex flex-wrap gap-1">
                {PRESET_KEYS.map((key) => {
                  const preset = t(key);
                  return (
                    <button
                      key={key}
                      type="button"
                      disabled={retranslating}
                      onClick={() => {
                        setInstruction(preset);
                        void runRetranslate(preset);
                      }}
                      className="rounded-full border border-border bg-background px-2 py-0.5 text-[11px] text-foreground transition-colors hover:bg-muted"
                    >
                      {preset}
                    </button>
                  );
                })}
              </div>
              <div className="flex gap-1.5">
                <input
                  value={instruction}
                  onChange={(e) => setInstruction(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      void runRetranslate(instruction);
                    }
                  }}
                  placeholder={t("retranslate.placeholder")}
                  className="h-7 min-w-0 flex-1 rounded-md border border-input bg-background px-2 text-xs text-foreground outline-none focus-visible:border-ring"
                />
                <Button
                  type="button"
                  size="xs"
                  disabled={retranslating}
                  onClick={() => void runRetranslate(instruction)}
                >
                  {t("retranslate.apply")}
                </Button>
              </div>
            </div>
          ) : null}
          <Textarea
            ref={textareaRef}
            aria-label={t("regionCard.translationAria", { id: label })}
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
            {missingRenderGeometry
              ? t("regionCard.missingRenderInputs")
              : requiresTranslationBeforeApproval
              ? t("regionCard.enterTranslation")
              : fontUnavailable
              ? t("regionCard.fontHint")
              : forceRendered
              ? t("regionCard.forceHint")
              : lowConfidenceOnly
              ? t("regionCard.lowConfidenceHint")
              : t("regionCard.approvalHint")}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            {hasMaskWarning ? (
              <Button
                type="button"
                size="sm"
                variant="secondary"
                onClick={onViewMask}
                disabled={!maskAvailable}
                title={maskAvailable ? t("regionCard.viewMaskTitle") : t("regionCard.noMask")}
              >
                {maskAvailable ? t("regionCard.viewMask") : t("regionCard.noMask")}
              </Button>
            ) : null}
            <Button
              type="button"
              size="sm"
              variant={lowConfidenceOnly ? "default" : "outline"}
              onClick={onApproveAndRender}
              disabled={approvalDisabled || !hasRenderInputs(region, targetLanguage)}
              aria-label={t("regionCard.approveAria", { id: label })}
            >
              {approving
                ? t("regionCard.approving")
                : fontUnavailable
                ? t("regionCard.changeFont")
                : t("regionCard.approve")}
            </Button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
