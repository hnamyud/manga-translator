"use client";

import { useEffect, useMemo, useState } from "react";
import { toast } from "sonner";
import { BoxSelect, Combine, FolderOpen, Hand, MoreHorizontal, Play, Redo2, RefreshCw, ScanText, Scissors, Square, Trash2, Undo2 } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import {
  BubbleTranslation,
  ChapterState,
  imageUrl,
  ocrRegion,
  PageArtifacts,
  PageResult,
  ReadingDirection,
  redetectPage,
  Region,
  SourceLanguage,
  TargetLanguage,
  TargetLanguageOption,
} from "@/lib/api-client";
import { StageWorkbench, buildPreviewOptions, PageSelector } from "@/components/stage-workbench";
import { WorkbenchSplit } from "@/components/workbench-split";
import { RegionFieldsEditor } from "@/components/region-fields-editor";
import { OcrBoxOverlay, OcrCanvasTool } from "@/components/ocr-box-overlay";
import { Button } from "@/components/ui/button";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs } from "@/components/ui/preview-tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useI18n } from "@/components/i18n-provider";
import { languageLabel, sourceLanguageLabel } from "@/lib/i18n";

type OcrWorkbenchProps = {
  folderPath: string;
  onFolderPathChange: (value: string) => void;
  selectedPage: PageResult | null;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  sourceLanguage: SourceLanguage;
  onSourceLanguageChange: (value: SourceLanguage) => void;
  targetLanguage: TargetLanguage;
  targetLanguageOptions: TargetLanguageOption[];
  onTargetLanguageChange: (value: TargetLanguage) => void;
  readingDirection: ReadingDirection;
  onReadingDirectionChange: (value: ReadingDirection) => void;
  running: boolean;
  chapterState: ChapterState;
  backupPath: string | null;
  error: string | null;
  onStartOcr: (replaceExisting: boolean, ignoreReviewWarnings: boolean) => Promise<boolean>;
  onCancel: () => void;
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
};

export function OcrWorkbench({
  folderPath,
  onFolderPathChange,
  selectedPage,
  pages,
  selectedPageIndex,
  onSelectPage,
  sourceLanguage,
  onSourceLanguageChange,
  targetLanguage,
  targetLanguageOptions,
  onTargetLanguageChange,
  readingDirection,
  onReadingDirectionChange,
  running,
  chapterState,
  backupPath,
  error,
  onStartOcr,
  onCancel,
  onPageBubblesChange,
}: OcrWorkbenchProps) {
  const { locale, t } = useI18n();
  const [ignoreReviewWarnings, setIgnoreReviewWarnings] = useState(false);
  const [artifactEpoch, setArtifactEpoch] = useState(0);

  async function start() {
    if (!folderPath.trim()) {
      toast.error(t("ocr.empty"));
      return;
    }
    const replacing = chapterState !== "none";
    if (replacing && !window.confirm(t("ocr.rerunConfirm"))) {
      return;
    }
    const started = await onStartOcr(replacing, ignoreReviewWarnings);
    if (started) setArtifactEpoch((current) => current + 1);
  }

  const controls = (
    <div className="flex min-w-0 flex-1 flex-col items-stretch gap-2 xl:flex-none">
      {/* Hàng 1: chọn nội dung nguồn — folder + trang đang sửa */}
      <div className="flex min-w-0 items-center gap-2">
        <div className="flex min-w-0 flex-1 items-center gap-1 rounded-md border border-input bg-background pl-2 shadow-xs focus-within:border-ring focus-within:ring-3 focus-within:ring-ring/50 xl:w-64 xl:flex-none">
          <FolderOpen className="size-3.5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <input
            value={folderPath}
            readOnly
            disabled={running}
            placeholder={t("ocr.folder")}
            aria-label={t("ocr.folder")}
            title={folderPath || t("ocr.folder")}
            className="h-7 min-w-0 flex-1 border-0 bg-transparent px-1 text-xs text-foreground outline-none"
          />
          <Button type="button" size="icon-sm" variant="ghost" onClick={() => onFolderPathChange("")} disabled={running} aria-label={t("projects.back")}>
            <FolderOpen className="size-3.5" />
          </Button>
        </div>
        <span className="h-5 w-px shrink-0 bg-border" aria-hidden="true" />
        <PageSelector
          pages={pages}
          selectedPageIndex={selectedPageIndex}
          onSelectPage={onSelectPage}
          className="w-44"
        />
      </div>

      {/* Hàng 2: chạy pipeline — ngôn ngữ + tuỳ chọn + nút chạy */}
      <div className="flex min-w-0 items-center gap-1.5">
        <div className="flex items-center gap-1">
          <Select value={sourceLanguage} onValueChange={(value) => onSourceLanguageChange(value as SourceLanguage)} disabled={running}>
            <SelectTrigger size="sm" className="w-24" aria-label={t("ocr.sourceLanguage")}><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="ja">{sourceLanguageLabel(locale, "ja")}</SelectItem>
              <SelectItem value="en">{sourceLanguageLabel(locale, "en")}</SelectItem>
              <SelectItem value="ko">{sourceLanguageLabel(locale, "ko")}</SelectItem>
              <SelectItem value="zh">{sourceLanguageLabel(locale, "zh")}</SelectItem>
            </SelectContent>
          </Select>
          <span className="px-0.5 text-xs text-muted-foreground" aria-hidden="true">→</span>
          <Select value={targetLanguage} onValueChange={(value) => onTargetLanguageChange(value as TargetLanguage)} disabled={running}>
            <SelectTrigger size="sm" className="w-28" aria-label={t("ocr.manualLanguage")}><SelectValue /></SelectTrigger>
            <SelectContent>{targetLanguageOptions.map((language) => <SelectItem key={language.code} value={language.code}>{languageLabel(locale, language.code)}</SelectItem>)}</SelectContent>
          </Select>
        </div>
        <span className="min-w-4 flex-1" />
        <DropdownMenu.Root>
          <DropdownMenu.Trigger asChild>
            <Button type="button" size="icon-sm" variant="outline" aria-label={t("ocr.moreOptions")}>
              <MoreHorizontal className="size-3.5" />
            </Button>
          </DropdownMenu.Trigger>
          <DropdownMenu.Portal>
            <DropdownMenu.Content
              align="end"
              sideOffset={6}
              className="z-50 min-w-52 rounded-md border border-border bg-popover p-1.5 text-xs text-popover-foreground shadow-md"
            >
              <div className="px-2 py-1.5">
                <p className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-muted-foreground">{t("ocr.readingDirection")}</p>
                <Select value={readingDirection} onValueChange={(value) => onReadingDirectionChange(value as ReadingDirection)} disabled={running}>
                  <SelectTrigger size="sm" className="w-full" aria-label={t("ocr.readingDirection")}><SelectValue /></SelectTrigger>
                  <SelectContent>
                    <SelectItem value="rtl">{t("ocr.rtl")}</SelectItem>
                    <SelectItem value="ltr">{t("ocr.ltr")}</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <DropdownMenu.Separator className="my-1 h-px bg-border" />
              <DropdownMenu.Item
                onSelect={(event) => {
                  event.preventDefault();
                  setIgnoreReviewWarnings((current) => !current);
                }}
                className="flex cursor-pointer items-center gap-2 rounded-sm px-2 py-1.5 outline-none hover:bg-muted data-highlighted:bg-muted"
              >
                <input
                  type="checkbox"
                  checked={ignoreReviewWarnings}
                  readOnly
                  disabled={running}
                  className="size-3.5 accent-amber-600"
                />
                <span>
                  {t("ocr.ignoreReview")}
                  <span className="block text-[10px] text-muted-foreground">{t("ocr.ignoreReviewHint")}</span>
                </span>
              </DropdownMenu.Item>
            </DropdownMenu.Content>
          </DropdownMenu.Portal>
        </DropdownMenu.Root>
        {running ? (
          <Button type="button" size="sm" variant="outline" onClick={onCancel}><Square className="size-3" />{t("common.cancel")}</Button>
        ) : (
          <Button type="button" size="sm" onClick={() => void start()}><Play className="size-3" />{t("ocr.run")}</Button>
        )}
      </div>
    </div>
  );

  return (
    <StageWorkbench
      title={t("ocr.title")}
      description={t("ocr.description")}
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
      pages={pages}
      selectedPageIndex={selectedPageIndex}
      onSelectPage={onSelectPage}
      headerActions={controls}
      hidePageSelector
      refreshKey={artifactEpoch}
      loadingMessage={t("ocr.loading")}
      emptyArtifactNode={<OcrEmptyState chapterState={chapterState} backupPath={backupPath} error={error} />}
    >
      {({ artifacts }) => {
        return (
          <OcrWorkbenchBody
            key={`${selectedPage!.page_id}|${targetLanguage}|${artifactEpoch}`}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            page={selectedPage!}
            sourceLanguage={sourceLanguage}
            targetLanguage={targetLanguage}
            readingDirection={readingDirection}
            batchRunning={running}
            onPageBubblesChange={onPageBubblesChange}
            onRedetected={() => setArtifactEpoch((current) => current + 1)}
          />
        );
      }}
    </StageWorkbench>
  );
}

function OcrEmptyState({ chapterState, backupPath, error }: { chapterState: ChapterState; backupPath: string | null; error: string | null }) {
  const { t } = useI18n();
  return (
    <div className="flex h-full min-h-0 flex-1 items-center justify-center p-6">
      <div className="max-w-md rounded-md border border-dashed border-border bg-background/60 px-6 py-5 text-center">
        <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">Phase A · {chapterState}</p>
        <p className="mt-2 text-sm text-foreground">{t("ocr.empty")}</p>
        {error ? <p className="mt-2 text-xs text-destructive">{error}</p> : null}
        {backupPath ? <p className="mt-2 break-all text-[11px] text-muted-foreground">Backup: {backupPath}</p> : null}
      </div>
    </div>
  );
}

function OcrWorkbenchBody({
  artifacts,
  folderPath,
  page,
  sourceLanguage,
  targetLanguage,
  readingDirection,
  batchRunning,
  onPageBubblesChange,
  onRedetected,
}: {
  artifacts: PageArtifacts;
  folderPath: string;
  page: PageResult;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  readingDirection: ReadingDirection;
  batchRunning: boolean;
  onPageBubblesChange: OcrWorkbenchProps["onPageBubblesChange"];
  onRedetected: () => void;
}) {
  const { t } = useI18n();
  const editor = usePageMetadataEditor({ folderPath, pageId: page.page_id!, initialArtifacts: artifacts, sourceLanguage });
  const [redetecting, setRedetecting] = useState(false);
  const [runningBoxOcr, setRunningBoxOcr] = useState(false);
  const [canvasTool, setCanvasTool] = useState<OcrCanvasTool>("pan");
  const [multiSelectedIds, setMultiSelectedIds] = useState<string[]>([]);
  const [landscape, setLandscape] = useState(false);
  const [split, setSplit] = useState(0.66);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) editor.redo();
        else editor.undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        editor.redo();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [editor]);
  const previewOptions = useMemo(
    () => buildPreviewOptions(
      editor.artifacts,
      ["source", "detect", "bubble-mask", "mask", "clean"],
      {
        source: t("preview.source"),
        detect: t("preview.detect"),
        "bubble-mask": t("preview.bubbleMask"),
        mask: t("preview.mask"),
        clean: t("preview.clean"),
      },
    ),
    [editor.artifacts, t],
  );
  const busy = editor.saving || editor.loadingMetadata || editor.hasJsonErrors || redetecting || runningBoxOcr;

  async function runOcrForSelected() {
    const region = editor.selectedRegion;
    if (!region || !Array.isArray(region.bbox) || region.bbox.length !== 4) return;
    const bbox = region.bbox.map((v) => Math.round(Number(v))) as [number, number, number, number];
    setRunningBoxOcr(true);
    try {
      const res = await ocrRegion({
        folder_path: folderPath,
        page_id: page.page_id!,
        bbox,
        source_lang: sourceLanguage,
      });
      editor.updateRegion(region.id, {
        source_text: res.source_text,
        confidence: res.confidence,
      });
      toast.success(t("ocrCanvas.ocrDone"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setRunningBoxOcr(false);
    }
  }

  function handleToggleMulti(id: string) {
    setMultiSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id],
    );
  }

  function handleMergeSelected() {
    const ids = multiSelectedIds.length >= 2
      ? multiSelectedIds
      : editor.selectedRegionId
        ? Array.from(new Set([editor.selectedRegionId, ...multiSelectedIds]))
        : multiSelectedIds;
    if (ids.length < 2) return;
    editor.mergeRegions(ids);
    setMultiSelectedIds([]);
  }

  async function save() {
    try {
      const saved = await editor.saveMetadata();
      if (saved) onPageBubblesChange(page.page, metadataBubbles(saved.regions ?? [], sourceLanguage, targetLanguage), editor.artifacts.clean_image_path);
      toast.success(t("ocr.saved"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function rerunPhaseA() {
    if (batchRunning || !window.confirm(t("ocr.rerunPageConfirm"))) return;
    setRedetecting(true);
    try {
      const result = await redetectPage({ folder_path: folderPath, page_id: page.page_id!, source_lang: sourceLanguage, reading_direction: readingDirection, target_lang: targetLanguage });
      onPageBubblesChange(page.page, result.bubbles, result.artifacts.clean_image_path);
      toast.success(t("ocr.rerunSuccess", { ready: result.ready_count, review: result.review_count }));
      onRedetected();
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setRedetecting(false);
    }
  }

  return (
    <WorkbenchSplit
      landscape={landscape}
      split={split}
      onSplitChange={setSplit}
      preview={
        <PreviewTabs
          options={previewOptions}
          imageUrlFn={(path) => `${imageUrl(path)}&v=${editor.artifactVersion}`}
          emptyMessage={t("ocr.previewEmpty")}
          onAspectChange={(ratio) => setLandscape(ratio > 1)}
          panDisabled={canvasTool !== "pan"}
          toolbarExtra={
            <div className="flex flex-wrap items-center gap-1">
              <Button type="button" size="xs" variant={canvasTool === "pan" ? "secondary" : "ghost"} onClick={() => setCanvasTool("pan")} title={t("ocrCanvas.pan")}>
                <Hand className="size-3" />
              </Button>
              <Button type="button" size="xs" variant={canvasTool === "edit" ? "secondary" : "ghost"} onClick={() => setCanvasTool("edit")} title={t("ocrCanvas.edit")}>
                <BoxSelect className="size-3" />
                <span className="hidden sm:inline">{t("ocrCanvas.edit")}</span>
              </Button>
              <Button type="button" size="xs" variant={canvasTool === "draw" ? "secondary" : "ghost"} onClick={() => setCanvasTool("draw")} title={t("ocrCanvas.draw")}>
                <span className="text-[10px] font-mono">+Box</span>
              </Button>
              <Button type="button" size="xs" variant="outline" disabled={busy || !editor.selectedRegion} onClick={() => void runOcrForSelected()} title={t("ocrCanvas.runOcr")}>
                <ScanText className={cn("size-3", runningBoxOcr && "animate-pulse")} />
              </Button>
              <Button type="button" size="xs" variant="outline" disabled={busy || multiSelectedIds.length < 2} onClick={handleMergeSelected} title={t("ocrCanvas.merge")}>
                <Combine className="size-3" />
              </Button>
              <Button type="button" size="xs" variant="outline" disabled={busy || !editor.selectedRegion} onClick={() => editor.selectedRegion && editor.splitRegion(editor.selectedRegion.id, "horizontal")} title={t("ocrCanvas.splitH")}>
                <Scissors className="size-3" />
              </Button>
              <Button type="button" size="xs" variant="outline" disabled={busy || !editor.selectedRegion} onClick={() => editor.selectedRegion && editor.deleteRegion(editor.selectedRegion.id)} title={t("ocrCanvas.delete")}>
                <Trash2 className="size-3" />
              </Button>
            </div>
          }
          renderOverlay={({ natural, scale }) => (
            <OcrBoxOverlay
              regions={editor.regions}
              selectedId={editor.selectedRegion?.id != null ? String(editor.selectedRegion.id) : null}
              multiSelectedIds={multiSelectedIds}
              natural={natural}
              scale={scale}
              tool={canvasTool}
              onSelect={editor.setSelectedRegionId}
              onToggleMultiSelect={handleToggleMulti}
              onUpdateBox={(id, bbox, textBoxes) =>
                editor.updateRegion(id, {
                  bbox,
                  text_boxes: textBoxes,
                  processing_state: "review",
                })
              }
              onCreateBox={(bbox) => {
                editor.addRegion(bbox);
                setCanvasTool("edit");
              }}
            />
          )}
        />
      }
      inspector={
        <>
          <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
            <div><h2 className="font-mono text-xs uppercase tracking-tight text-foreground">{t("ocr.regions")}</h2><p className="mt-1 text-xs text-muted-foreground">{t("ocr.regionSummary", { count: editor.regions.length, language: targetLanguage.toUpperCase() })}</p></div>
            <div className="flex flex-wrap gap-2">
              <Button type="button" size="icon-sm" variant="ghost" onClick={editor.undo} disabled={!editor.canUndo || busy} aria-label={t("common.undo")} title={t("common.undo")}><Undo2 className="size-3.5" /></Button>
              <Button type="button" size="icon-sm" variant="ghost" onClick={editor.redo} disabled={!editor.canRedo || busy} aria-label={t("common.redo")} title={t("common.redo")}><Redo2 className="size-3.5" /></Button>
              <Button size="sm" variant="outline" onClick={() => void save()} disabled={busy}>{editor.saving ? t("common.saving") : t("ocr.saveMetadata")}</Button>
              <Button size="sm" variant="outline" onClick={() => void rerunPhaseA()} disabled={busy || batchRunning} title={batchRunning ? t("ocr.waitBatch") : undefined}><RefreshCw className={cn("size-3", redetecting && "animate-spin")} />{t("ocr.rerun")}</Button>
            </div>
          </header>
          {editor.status ? <p className="shrink-0 border-b border-border px-4 py-2 text-xs text-muted-foreground">{editor.status}</p> : null}
          {editor.loadingMetadata ? <WorkbenchMessage message={t("ocr.loadingMetadata")} /> : editor.error ? <WorkbenchMessage message={editor.error} tone="error" /> : editor.regions.length === 0 ? <WorkbenchMessage message={t("ocr.noRegions")} /> : (
            <div className="grid min-h-0 flex-1 grid-rows-[minmax(9rem,2fr)_minmax(12rem,3fr)]">
              <RegionTable regions={editor.regions} selectedId={editor.selectedRegionId} onSelect={editor.setSelectedRegionId} targetLanguage={targetLanguage} />
              <RegionFieldsEditor
                region={editor.selectedRegion}
                jsonDrafts={editor.jsonDrafts}
                jsonErrors={editor.jsonErrors}
                onTextChange={(sourceText) => editor.updateSelectedRegion({ source_text: sourceText })}
                onTypeChange={(type) => editor.updateSelectedRegion({ type })}
                onProcessingStateChange={(processingState) => editor.updateSelectedRegion({ processing_state: processingState, review_reasons: processingState === "ready" ? [] : (editor.selectedRegion?.review_reasons ?? []) })}
                onRenderPatch={(patch) => editor.selectedRegion && editor.updateRegion(editor.selectedRegion.id, { render: { ...(editor.selectedRegion.render ?? {}), ...patch } })}
                onJsonChange={(field, value) => editor.selectedRegion && editor.updateJsonField(editor.selectedRegion.id, field, value)}
                extra={
                  <label className="grid gap-2 text-xs text-muted-foreground">
                    <span>{t("ocr.manualTranslation", { language: targetLanguage.toUpperCase() })}</span>
                    <Textarea
                      value={String(editor.selectedRegion?.translations?.[targetLanguage] ?? "")}
                      onChange={(event) => editor.selectedRegion && editor.updateRegionTranslation(editor.selectedRegion.id, targetLanguage, event.target.value)}
                      className="field-sizing-fixed min-h-24 resize-y font-mono text-xs"
                    />
                  </label>
                }
              />
            </div>
          )}
        </>
      }
    />
  );
}

function RegionTable({ regions, selectedId, onSelect, targetLanguage }: { regions: Region[]; selectedId: string | null; onSelect: (id: string) => void; targetLanguage: TargetLanguage }) {
  const { t } = useI18n();
  return <div className="min-h-0 overflow-auto border-b border-border"><table className="w-full table-fixed border-collapse text-left text-xs"><thead className="sticky top-0 bg-card"><tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground"><th className="w-20 px-3 py-2">ID</th><th className="w-20 px-3 py-2">{t("ocr.tableType")}</th><th className="w-20 px-3 py-2">State</th><th className="px-3 py-2">OCR</th><th className="w-16 px-3 py-2">{t("ocr.tableTranslation")}</th></tr></thead><tbody>{regions.map((region, index) => <tr key={region.id} onClick={() => onSelect(String(region.id))} className={cn("cursor-pointer border-b border-border align-top hover:bg-muted/30", String(region.id) === String(selectedId) ? "bg-primary/10" : index % 2 === 0 ? "bg-background" : "bg-muted/10")}><td className="truncate px-3 py-2 font-mono text-[11px]">{region.id}</td><td className="px-3 py-2 text-muted-foreground">{region.type}</td><td className="px-3 py-2 text-muted-foreground">{region.processing_state ?? "ready"}</td><td className="truncate px-3 py-2">{region.source_text?.trim() || "-"}</td><td className="px-3 py-2">{String(region.translations?.[targetLanguage] ?? "").trim() ? t("common.yes") : "-"}</td></tr>)}</tbody></table></div>;
}

function metadataBubbles(regions: Region[], sourceLanguage: SourceLanguage, targetLanguage: TargetLanguage): BubbleTranslation[] {
  return regions.map((region, index) => ({ id: Number(region.numeric_id ?? index + 1), source_text: String(region.source_text ?? ""), translated_text: String(region.translations?.[targetLanguage] ?? ""), source_language: sourceLanguage, target_language: targetLanguage }));
}
