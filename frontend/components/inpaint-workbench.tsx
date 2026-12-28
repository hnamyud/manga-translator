"use client";

import { useEffect, useRef, useState } from "react";
import { Eraser, Hand, Paintbrush, Redo2, RotateCcw, Trash2, Undo2 } from "lucide-react";
import { toast } from "sonner";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import { RegionFieldsEditor } from "@/components/region-fields-editor";
import { InpaintBrushTool, InpaintMaskOverlay, InpaintMaskOverlayHandle } from "@/components/inpaint-mask-overlay";
import {
  imageUrl,
  inpaintCustomMask,
  PageArtifacts,
  PageResult,
  Provider,
  Region,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { StageWorkbench, buildPreviewOptions } from "@/components/stage-workbench";
import { WorkbenchSplit } from "@/components/workbench-split";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs } from "@/components/ui/preview-tabs";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import { useI18n } from "@/components/i18n-provider";

type InpaintWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  running: boolean;
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
};

export function InpaintWorkbench({
  folderPath,
  selectedPage,
  pages,
  selectedPageIndex,
  onSelectPage,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  running,
  onPageBubblesChange,
}: InpaintWorkbenchProps) {
  const { t } = useI18n();
  return (
    <StageWorkbench
      title={t("inpaint.title")}
      description={t("inpaint.description")}
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
      pages={pages}
      selectedPageIndex={selectedPageIndex}
      onSelectPage={onSelectPage}
      loadingMessage={t("inpaint.loading")}
      emptyArtifactMessage={t("inpaint.emptyArtifact")}
    >
      {({ artifacts }) => {
        return (
          <InpaintWorkbenchBody
            key={`${folderPath.trim()}|${selectedPage!.page_id}|${targetLanguage}`}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            pageId={selectedPage!.page_id!}
            selectedPage={selectedPage!}
            provider={provider}
            style={style}
            sourceLanguage={sourceLanguage}
            targetLanguage={targetLanguage}
            running={running}
            onPageBubblesChange={onPageBubblesChange}
          />
        );
      }}
    </StageWorkbench>
  );
}

function InpaintWorkbenchBody({
  artifacts,
  folderPath,
  pageId,
  selectedPage,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  running,
  onPageBubblesChange,
}: {
  artifacts: PageArtifacts;
  folderPath: string;
  pageId: string;
  selectedPage: PageResult;
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  running: boolean;
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
}) {
const { t } = useI18n();
  const editor = usePageMetadataEditor({
    folderPath,
    pageId,
    initialArtifacts: artifacts,
    sourceLanguage,
  });
  const [landscape, setLandscape] = useState(false);
  const [split, setSplit] = useState(0.66);
  const [focusIds, setFocusIds] = useState<string[]>([]);
  const [brushTool, setBrushTool] = useState<InpaintBrushTool>("pan");
  const [brushSize, setBrushSize] = useState(24);
  const [strokeCount, setStrokeCount] = useState(0);
  const [applyingBrush, setApplyingBrush] = useState(false);
  const overlayRef = useRef<InpaintMaskOverlayHandle>(null);
  const {
    metadata,
    artifacts: localArtifacts,
    artifactVersion,
    regions,
    selectedRegion,
    jsonDrafts,
    jsonErrors,
    loadingMetadata,
    saving,
    regenerating,
    error,
    status,
    hasJsonErrors,
    setSelectedRegionId,
    updateSelectedRegion,
    updateJsonField,
    saveMetadata,
    regenerate,
    undo,
    redo,
    canUndo,
    canRedo,
    applyExternalArtifacts,
  } = editor;

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        redo();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [undo, redo]);

  async function handleApplyBrush() {
    const pngBase64 = overlayRef.current?.exportPngBase64();
    if (!pngBase64 || brushTool === "pan") return;
    setApplyingBrush(true);
    try {
      const res = await inpaintCustomMask({
        folder_path: folderPath,
        page_id: pageId,
        target_lang: targetLanguage,
        mask_png_base64: pngBase64,
        mode: brushTool === "restore" ? "restore" : "inpaint",
      });
      applyExternalArtifacts(res.artifacts);
      overlayRef.current?.clear();
      toast.success(
        brushTool === "restore" ? t("inpaintBrush.restored") : t("inpaintBrush.applied"),
      );
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setApplyingBrush(false);
    }
  }

  const previewOptions = buildPreviewOptions(localArtifacts, [
    "source",
    "detect",
    "bubble-mask",
    "mask",
    "clean",
    "final",
  ], {
    source: t("preview.source"),
    detect: t("preview.detect"),
    "bubble-mask": t("preview.bubbleMask"),
    mask: t("preview.mask"),
    clean: t("preview.clean"),
    final: t("preview.final"),
  });

  async function handleSave() {
    try {
      await saveMetadata();
      toast.success(t("inpaint.saved"));
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

async function handleRegenerate(focusRegionIds?: string[]) {
    if (!selectedPage) return;
    try {
      const result = await regenerate({
        provider,
        style,
        translateMissing: false,
        targetLanguage,
        focusRegionIds,
      });
      onPageBubblesChange(selectedPage.page, result.bubbles, result.artifacts.final_image_path);
      const warnings = result.warnings ?? [];
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      } else {
        toast.success(t("inpaint.regenerated"));
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  function toggleFocus(regionId: string) {
    setFocusIds((current) =>
      current.includes(regionId)
        ? current.filter((id) => id !== regionId)
        : [...current, regionId],
    );
  }

  const busy = running || saving || regenerating || applyingBrush || !metadata || hasJsonErrors;

  return (
    <WorkbenchSplit
      landscape={landscape}
      split={split}
      onSplitChange={setSplit}
      preview={
<PreviewTabs
          options={previewOptions}
          defaultValue="clean"
          imageUrlFn={(path) => `${imageUrl(path)}&v=${artifactVersion}`}
          emptyMessage={t("inpaint.previewEmpty")}
          onAspectChange={(ratio) => setLandscape(ratio > 1)}
          panDisabled={brushTool !== "pan"}
          toolbarExtra={
            <div className="flex flex-wrap items-center gap-1">
              <Button type="button" size="xs" variant={brushTool === "pan" ? "secondary" : "ghost"} onClick={() => setBrushTool("pan")} title={t("inpaintBrush.pan")}>
                <Hand className="size-3" />
              </Button>
              <Button type="button" size="xs" variant={brushTool === "inpaint" ? "secondary" : "ghost"} onClick={() => setBrushTool("inpaint")} title={t("inpaintBrush.inpaint")}>
                <Paintbrush className="size-3" />
                <span className="hidden sm:inline">{t("inpaintBrush.inpaint")}</span>
              </Button>
              <Button type="button" size="xs" variant={brushTool === "restore" ? "secondary" : "ghost"} onClick={() => setBrushTool("restore")} title={t("inpaintBrush.restore")}>
                <Eraser className="size-3" />
                <span className="hidden sm:inline">{t("inpaintBrush.restore")}</span>
              </Button>
              {brushTool !== "pan" ? (
                <>
                  <input
                    type="range"
                    min={6}
                    max={96}
                    value={brushSize}
                    onChange={(e) => setBrushSize(Number(e.target.value))}
                    aria-label={t("inpaintBrush.size")}
                    className="w-16 accent-primary"
                  />
                  <span className="font-mono text-[10px] text-muted-foreground w-7">{brushSize}px</span>
                  <Button type="button" size="xs" variant="ghost" disabled={strokeCount === 0 || applyingBrush} onClick={() => overlayRef.current?.undoStroke()} title={t("inpaintBrush.undoStroke")}>
                    <RotateCcw className="size-3" />
                  </Button>
                  <Button type="button" size="xs" variant="ghost" disabled={strokeCount === 0 || applyingBrush} onClick={() => overlayRef.current?.clear()} title={t("inpaintBrush.clear")}>
                    <Trash2 className="size-3" />
                  </Button>
                  <Button type="button" size="xs" disabled={strokeCount === 0 || busy} onClick={() => void handleApplyBrush()}>
                    {applyingBrush ? t("common.loading") : t("inpaintBrush.apply")}
                  </Button>
                </>
              ) : null}
            </div>
          }
          renderOverlay={({ natural, scale }) => (
            <InpaintMaskOverlay
              ref={overlayRef}
              natural={natural}
              scale={scale}
              tool={brushTool}
              brushSize={brushSize}
              onStrokeCountChange={setStrokeCount}
            />
          )}
        />
      }
      inspector={
        <>
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">{t("inpaint.regions")}</h2>
            <p className="mt-1 text-xs text-muted-foreground">{t("inpaint.regionSummary", { count: regions.length })}</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
<Button type="button" size="icon-sm" variant="ghost" onClick={undo} disabled={!canUndo || busy} aria-label={t("common.undo")} title={t("common.undo")}><Undo2 className="size-3.5" /></Button>
            <Button type="button" size="icon-sm" variant="ghost" onClick={redo} disabled={!canRedo || busy} aria-label={t("common.redo")} title={t("common.redo")}><Redo2 className="size-3.5" /></Button>
            <Button size="sm" variant="outline" onClick={() => void handleSave()} disabled={busy}>
              {running ? t("inpaint.batchRunning") : saving ? t("common.saving") : t("inpaint.saveMetadata")}
            </Button>
            <Button size="sm" onClick={() => void handleRegenerate()} disabled={busy}>
              {running ? t("inpaint.batchRunning") : regenerating ? t("common.loading") : t("inpaint.regenerate")}
            </Button>
            <Button
              size="sm"
              variant="secondary"
              onClick={() => void handleRegenerate(focusIds)}
              disabled={busy || focusIds.length === 0}
            >
              {t("inpaint.regenerateFocused", { count: focusIds.length })}
            </Button>
          </div>
        </div>

        {status ? (
          <div className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{status}</div>
        ) : null}

        {loadingMetadata ? (
          <WorkbenchMessage message={t("inpaint.loadingMetadata")} />
        ) : error ? (
          <WorkbenchMessage message={error} tone="error" />
        ) : regions.length === 0 ? (
          <WorkbenchMessage message={t("inpaint.noRegions")} />
        ) : (
          <div className="grid min-h-0 flex-1 grid-rows-[minmax(9rem,2fr)_minmax(12rem,3fr)]">
            <div className="min-h-0 overflow-auto">
              <table className="w-full table-fixed border-collapse text-left text-xs">
                <thead className="sticky top-0 bg-card">
<tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground">
                    <th className="px-4 py-3">{t("inpaint.focus")}</th>
                    <th className="px-4 py-3">ID</th>
                    <th className="px-4 py-3">{t("inpaint.type")}</th>
                    <th className="px-4 py-3">State</th>
                    <th className="px-4 py-3">{t("inpaint.participates")}</th>
                  </tr>
                </thead>
                <tbody>
                  {regions.map((region, index) => (
                    <tr
                      key={region.id}
                      onClick={() => setSelectedRegionId(String(region.id))}
                      className={cn(
                        "cursor-pointer border-b border-border align-top hover:bg-muted/30",
                        String(region.id) === String(selectedRegion?.id)
                          ? "bg-primary/10"
                          : index % 2 === 0
                            ? "bg-background"
                            : "bg-muted/10",
                      )}
                    >
                      <td className="px-4 py-3">
                        <input
                          type="checkbox"
                          aria-label={`${t("inpaint.focus")} ${region.id}`}
                          checked={focusIds.includes(String(region.id))}
                          onClick={(event) => event.stopPropagation()}
                          onChange={() => toggleFocus(String(region.id))}
                          className="size-3.5 accent-[var(--chart-3)]"
                        />
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-foreground">{region.id}</td>
                      <td className="px-4 py-3 text-muted-foreground">{region.type}</td>
                      <td className="px-4 py-3 text-muted-foreground">{region.processing_state ?? "ready"}</td>
                      <td className="px-4 py-3 text-muted-foreground">
                        {participatesInInpaint(region) ? t("common.yes") : t("common.no")}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <RegionFieldsEditor
              region={selectedRegion}
              jsonDrafts={jsonDrafts}
              jsonErrors={jsonErrors}
              onTextChange={(sourceText) => updateSelectedRegion({ source_text: sourceText })}
              onTypeChange={(type) => updateSelectedRegion({ type })}
              onProcessingStateChange={(processingState) => updateSelectedRegion({
                processing_state: processingState,
                review_reasons: processingState === "ready" ? [] : (selectedRegion?.review_reasons ?? []),
              })}
              onRenderPatch={(patch) => {
                const current = selectedRegion?.render ?? {};
                const next = { ...current, ...patch };
                for (const [key, value] of Object.entries(next)) {
                  if (value === undefined) delete next[key];
                }
                updateSelectedRegion({ render: next });
              }}
              onJsonChange={(field, value) => {
                if (!selectedRegion) return;
                updateJsonField(selectedRegion.id, field, value);
              }}
            />
          </div>
        )}
        </>
      }
    />
  );
}

function participatesInInpaint(region: Region): boolean {
  return (region.processing_state ?? "ready") === "ready"
    && String(region.type ?? "") !== "sfx"
    && Array.isArray(region.text_boxes)
    && region.text_boxes.length > 0
    && String(region.source_text ?? "").trim().length > 0;
}
