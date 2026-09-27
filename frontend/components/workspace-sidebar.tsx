"use client";

import { useState } from "react";
import { toast } from "sonner";
import { AlertTriangle, CheckCircle, ChevronDown, ChevronUp, Image as ImageIcon, Languages, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import {
  getPageMetadata,
  imageUrl,
  PageResult,
  Provider,
  ReadingDirection,
  regeneratePage,
  SourceLanguage,
  Style,
  TargetLanguage,
  TargetLanguageOption,
} from "@/lib/api-client";
import { hasRenderInputs, needsReview } from "@/lib/review-approval";
import {
  countAttentionPages,
  findNextAttentionIndex,
  pageNeedsAttention,
} from "@/lib/page-diagnostics";
import { useI18n } from "@/components/i18n-provider";
import { languageLabel, sourceLanguageLabel, type TranslationKey } from "@/lib/i18n";

type Props = {
  folderPath: string;
  onFolderPathChange: (path: string) => void;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  targetLanguageOptions: TargetLanguageOption[];
  initializationSettled: boolean;
  readingDirection: ReadingDirection;
  modelName: string;
  onProviderChange: (provider: Provider) => void;
  onStyleChange: (style: Style) => void;
  onSourceLanguageChange: (language: SourceLanguage) => void;
  onTargetLanguageChange: (language: TargetLanguage) => void;
  onReadingDirectionChange: (direction: ReadingDirection) => void;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  running: boolean;
  error: string | null;
  onStart: (ignoreReviewWarnings: boolean) => Promise<boolean>;
  onCancel: () => void;
  onPageRegenerated: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
    diagnostics?: PageResult["diagnostics"],
  ) => void;
};

type DiagnosticBadge = {
  label: string;
  title: string;
  needsAttention: boolean;
};

const DIAGNOSTIC_QUALITY_LABELS: Record<string, TranslationKey> = {
  ok: "quality.ok",
  partial: "quality.partial",
  review: "quality.review",
  preserved: "quality.preserved",
};

function diagnosticBadge(page: PageResult, t: ReturnType<typeof useI18n>["t"]): DiagnosticBadge | null {
  const diagnostics = page.diagnostics;
  if (!diagnostics) return null;
  const qualityKey = DIAGNOSTIC_QUALITY_LABELS[diagnostics.quality];
  const label = qualityKey ? t(qualityKey) : diagnostics.quality;
  return {
    label,
    title: t("quality.summary", { label, ...diagnostics.counts }),
    needsAttention: diagnostics.quality !== "ok",
  };
}

export function WorkspaceSidebar({
  folderPath,
  onFolderPathChange,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  targetLanguageOptions,
  initializationSettled,
  readingDirection,
  modelName,
  onProviderChange,
  onStyleChange,
  onSourceLanguageChange,
  onTargetLanguageChange,
  onReadingDirectionChange,
  pages,
  selectedPageIndex,
  onSelectPage,
  running,
  error,
  onStart,
  onCancel,
  onPageRegenerated,
}: Props) {
  const { locale, t } = useI18n();
  const [attentionOnly, setAttentionOnly] = useState(false);
  const [rerunning, setRerunning] = useState(false);
  const [ignoreReviewWarnings, setIgnoreReviewWarnings] = useState(false);
  const selectedPage =
    selectedPageIndex != null ? pages[selectedPageIndex] ?? null : null;
  const attentionCount = countAttentionPages(pages);
  const listEntries = pages
    .map((page, index) => ({ page, index }))
    .filter(({ page }) => !attentionOnly || pageNeedsAttention(page));
  const selectedTarget = targetLanguageOptions.find(
    (language) => language.code === targetLanguage,
  );
  const sameLanguage = sourceLanguage === targetLanguage;
  const targetUnavailable = !selectedTarget || !selectedTarget.font_support.ready;

  async function handleRerunSelected() {
    if (!selectedPage?.page_id || !folderPath.trim()) {
      toast.error(t("sidebar.selectPage"));
      return;
    }
    setRerunning(true);
    try {
      const metadata = await getPageMetadata({
        folder_path: folderPath.trim(),
        page_id: selectedPage.page_id,
      });
      const renderCandidates = (metadata.regions ?? []).filter((region) =>
        hasRenderInputs(region, targetLanguage),
      );
      const reviewOverrideRegionIds = renderCandidates
        .filter((region) =>
          needsReview(region, targetLanguage) ||
          (region.translation_diagnostics?.[targetLanguage]?.errors ?? []).some(
            (error) => error.startsWith("semantic_qa_"),
          ),
        )
        .map((region) => String(region.id));
      const result = await regeneratePage({
        folder_path: folderPath.trim(),
        page_id: selectedPage.page_id,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        provider,
        style,
        translate_missing: false,
        review_override_region_ids: reviewOverrideRegionIds,
      });
      onPageRegenerated(
        selectedPage.page,
        result.bubbles,
        result.artifacts.final_image_path,
        result.diagnostics ?? null,
      );
      const renderedCount = result.rendered_count ?? 0;
      if (renderedCount < renderCandidates.length) {
        toast.warning(t("translate.renderPartial", {
          count: renderCandidates.length - renderedCount,
        }));
      } else {
        toast.success(t("sidebar.rerendered", { page: selectedPage.page }));
      }
      if (result.warnings?.length) toast.warning(result.warnings.join(" "));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setRerunning(false);
    }
  }

  async function handleStart() {
    const reviewOverride = ignoreReviewWarnings;
    if (await onStart(reviewOverride)) {
      setIgnoreReviewWarnings(false);
    }
  }

  return (
    <aside
      className="flex w-[280px] shrink-0 flex-col border-r border-border bg-card"
      aria-label={t("sidebar.workspaceFiles")}
    >
      <div className="flex flex-col gap-3 p-4">
        <Button
          type="button"
          variant="secondary"
          onClick={() => onFolderPathChange("")}
          disabled={running}
          className="w-full"
        >
          {t("projects.back")}
        </Button>
        <Input
          aria-label={t("sidebar.folderPath")}
          value={folderPath}
          readOnly
          placeholder="D:\\Manga\\Chapter01"
          disabled={running}
          className="font-mono text-xs"
        />
        <div className="grid grid-cols-2 gap-2">
          <Select value={provider} onValueChange={(value) => onProviderChange(value as Provider)} disabled={running || !initializationSettled}>
            <SelectTrigger size="sm" className="w-full" aria-label="Provider">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="anthropic">Anthropic</SelectItem>
              <SelectItem value="google">Google</SelectItem>
              <SelectItem value="openai">OpenAI</SelectItem>
            </SelectContent>
          </Select>
          <Select value={style} onValueChange={(value) => onStyleChange(value as Style)} disabled={running || !initializationSettled}>
            <SelectTrigger size="sm" className="w-full" aria-label={t("sidebar.style")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="scanlation">scanlation</SelectItem>
              <SelectItem value="literal">literal</SelectItem>
              <SelectItem value="casual">casual</SelectItem>
              <SelectItem value="formal">formal</SelectItem>
            </SelectContent>
          </Select>
        </div>
        <label className="grid gap-1.5">
          <span className="font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
            {t("sidebar.translateTo")}
          </span>
          <Select
            value={targetLanguage}
            onValueChange={(value) => onTargetLanguageChange(value as TargetLanguage)}
            disabled={running || !initializationSettled}
          >
            <SelectTrigger size="sm" className="w-full" aria-label={t("sidebar.translateTo")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              {targetLanguageOptions.map((language) => (
                <SelectItem
                  key={language.code}
                  value={language.code}
                  disabled={language.code === sourceLanguage || !language.font_support.ready}
                >
                  {languageLabel(locale, language.code)}
                  {!language.font_support.ready ? t("sidebar.fontMissing") : ""}
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
          {sameLanguage ? (
            <span className="text-[11px] text-destructive" role="alert">
              {t("sidebar.languagePairInvalid")}
            </span>
          ) : targetUnavailable ? (
            <span className="text-[11px] text-destructive" role="alert">
              {t("sidebar.fontUnsupported")}
            </span>
          ) : null}
        </label>
        <div className="grid grid-cols-2 gap-2">
          <Select
            value={sourceLanguage}
            onValueChange={(value) => onSourceLanguageChange(value as SourceLanguage)}
            disabled={running || !initializationSettled}
          >
            <SelectTrigger size="sm" className="w-full" aria-label={t("sidebar.sourceLanguage")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="ja">{sourceLanguageLabel(locale, "ja")}</SelectItem>
              <SelectItem value="en">{sourceLanguageLabel(locale, "en")}</SelectItem>
              <SelectItem value="ko">{sourceLanguageLabel(locale, "ko")}</SelectItem>
              <SelectItem value="zh">{sourceLanguageLabel(locale, "zh")}</SelectItem>
            </SelectContent>
          </Select>
          <Select
            value={readingDirection}
            onValueChange={(value) => onReadingDirectionChange(value as ReadingDirection)}
            disabled={running || !initializationSettled}
          >
            <SelectTrigger size="sm" className="w-full" aria-label={t("sidebar.readingDirection")}>
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectItem value="rtl">{t("sidebar.rtl")}</SelectItem>
              <SelectItem value="ltr">{t("sidebar.ltr")}</SelectItem>
            </SelectContent>
          </Select>
        </div>
        {modelName && (
          <div className="rounded-md border border-border bg-background/70 px-2.5 py-1.5">
            <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
              Model
            </p>
            <p className="truncate font-mono text-[11px] tabular-nums text-foreground">
              {modelName}
            </p>
          </div>
        )}
      </div>

      <div className="flex-1 overflow-y-auto px-2 pb-4">
        <h3 className="mb-2 px-2 font-mono text-[10px] uppercase tracking-widest text-muted-foreground">
          {t("sidebar.workspaceFiles")}
        </h3>
        <div className="mb-2 flex items-center gap-1 px-2">
          <button
            type="button"
            onClick={() => setAttentionOnly((v) => !v)}
            className={cn(
              "rounded-md border px-2 py-0.5 font-mono text-[10px] transition-colors",
              attentionOnly
                ? "border-amber-500/50 bg-amber-500/10 text-amber-700 dark:text-amber-400"
                : "border-border text-muted-foreground hover:bg-muted/70 hover:text-foreground",
            )}
            aria-pressed={attentionOnly}
          >
            {t("sidebar.attention", { count: attentionCount })}
          </button>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-6"
            aria-label={t("sidebar.previousAttention")}
            disabled={attentionCount === 0}
            onClick={() => {
              const idx = findNextAttentionIndex(pages, selectedPageIndex, -1);
              if (idx != null) onSelectPage(idx);
            }}
          >
            <ChevronUp className="size-3.5" />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            className="size-6"
            aria-label={t("sidebar.nextAttention")}
            disabled={attentionCount === 0}
            onClick={() => {
              const idx = findNextAttentionIndex(pages, selectedPageIndex, 1);
              if (idx != null) onSelectPage(idx);
            }}
          >
            <ChevronDown className="size-3.5" />
          </Button>
        </div>
        <div className="space-y-px">
          {listEntries.length === 0 ? (
            <div className="px-2 py-2 text-xs text-muted-foreground">
              {attentionOnly ? t("sidebar.noAttention") : t("sidebar.noPages")}
            </div>
          ) : (
            listEntries.map(({ page, index }) => {
              const isActive = index === selectedPageIndex;
              const diagnosticLabel = diagnosticBadge(page, t);
              const thumbPath = page.source_image_path ?? page.image_path ?? null;
              return (
                <button
                  key={`${page.page}-${page.name}`}
                  type="button"
                  onClick={() => onSelectPage(index)}
                  style={{ contentVisibility: "auto", containIntrinsicSize: "auto 44px" }}
                  className={cn(
                    "group flex w-full items-center gap-3 rounded-md px-2 py-1.5 text-left transition-colors duration-150",
                    isActive
                      ? "bg-muted text-foreground shadow-[inset_0_0_0_1px_color-mix(in_srgb,var(--border)_70%,transparent)]"
                      : "text-muted-foreground hover:bg-muted/70 hover:text-foreground",
                  )}
                >
                  {thumbPath ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={imageUrl(thumbPath)}
                      alt=""
                      loading="lazy"
                      className="size-8 shrink-0 rounded border border-border object-cover bg-muted"
                    />
                  ) : (
                    <ImageIcon className="size-4 shrink-0" aria-hidden="true" />
                  )}
                  <span className="flex-1 truncate font-mono text-xs">
                    {page.name || t("sidebar.page", { page: page.page })}
                  </span>
                  {page.status === "done" && diagnosticLabel ? (
                    <Badge
                      variant="outline"
                      className={cn(
                        "h-5 max-w-24 gap-1 px-1.5 font-mono text-[9px]",
                        diagnosticLabel.needsAttention &&
                          "border-amber-500/50 text-amber-700 dark:text-amber-400",
                      )}
                      title={diagnosticLabel.title}
                    >
                      {diagnosticLabel.needsAttention ? (
                        <AlertTriangle aria-hidden="true" />
                      ) : (
                        <CheckCircle aria-hidden="true" />
                      )}
                      <span className="truncate">{diagnosticLabel.label}</span>
                    </Badge>
                  ) : page.status === "done" ? (
                    <CheckCircle
                      className="size-3.5 text-foreground"
                      aria-label={t("sidebar.done")}
                    />
                  ) : null}
                  {page.status === "running" && (
                    <span
                      className="size-2 animate-pulse rounded-full bg-foreground"
                      aria-label={t("sidebar.processing")}
                    />
                  )}
                  {page.status === "failed" && (
                    <span
                      className="size-2 rounded-full bg-destructive"
                      aria-label={t("common.error")}
                    />
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>

      <div className="flex flex-col gap-2 border-t border-border p-4">
        <label
          className={cn(
            "flex cursor-pointer items-start gap-2.5 rounded-md border px-3 py-2.5 transition-colors",
            ignoreReviewWarnings
              ? "border-amber-500/60 bg-amber-500/10"
              : "border-border bg-background/70",
            running && "cursor-not-allowed opacity-60",
          )}
        >
          <input
            type="checkbox"
            checked={ignoreReviewWarnings}
            onChange={(event) => setIgnoreReviewWarnings(event.target.checked)}
            disabled={running}
            className="mt-0.5 size-3.5 shrink-0 accent-amber-600"
          />
          <span className="min-w-0">
            <span className="block text-xs font-medium text-foreground">
              {t("sidebar.ignoreReview")}
            </span>
            <span className="mt-1 block text-[10px] leading-4 text-muted-foreground">
              {t("sidebar.ignoreReviewHint")}
            </span>
          </span>
        </label>
        <Button
          type="button"
          variant="outline"
          disabled={running || rerunning || !selectedPage?.page_id}
          onClick={() => void handleRerunSelected()}
          className="w-full text-xs"
        >
          <RefreshCw className={cn("size-3.5", rerunning && "animate-spin")} aria-hidden="true" />
          {rerunning ? t("sidebar.rerendering") : t("sidebar.rerender")}
        </Button>
        <div className="grid grid-cols-[minmax(0,1fr)_72px] gap-2">
          <Button
            type="button"
            variant="default"
            onClick={() => void handleStart()}
            disabled={
              !initializationSettled || running || sameLanguage || targetUnavailable
            }
            className="min-w-0 text-xs font-medium"
          >
            <Languages className="size-3.5" aria-hidden="true" />
            {initializationSettled
              ? t("sidebar.translateToLanguage", { language: languageLabel(locale, targetLanguage) })
              : t("sidebar.loadingConfiguration")}
          </Button>
          <Button
            type="button"
            variant="outline"
            onClick={onCancel}
            disabled={!running}
            className="w-full"
          >
            {t("common.cancel")}
          </Button>
        </div>
        {error && (
          <p className="text-xs text-destructive" role="alert">
            {error}
          </p>
        )}
      </div>
    </aside>
  );
}
