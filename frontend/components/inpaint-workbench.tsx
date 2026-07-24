"use client";

import { toast } from "sonner";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import { RegionFieldsEditor } from "@/components/region-fields-editor";
import {
  imageUrl,
  PageArtifacts,
  PageResult,
  Provider,
  Region,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs, type PreviewOption } from "@/components/ui/preview-tabs";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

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
  onPageBubblesChange,
}: InpaintWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình Inpaint"
      description="Xem ảnh debug detect, mask, clean và ảnh final cho trang đang chọn. Chỉnh sửa metadata vùng rồi tạo lại artifact an toàn."
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
      pages={pages}
      selectedPageIndex={selectedPageIndex}
      onSelectPage={onSelectPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu inpaint." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        if (!selectedPage) {
          return <WorkbenchMessage message="Chọn trang trong tab Tệp tin." />;
        }

        if (!artifacts) {
          return <WorkbenchMessage message="Không có ảnh debug inpaint cho trang này." />;
        }

        if (!selectedPage.page_id) {
          return <WorkbenchMessage message="Trang chưa có dữ liệu Phase A." />;
        }

        return (
          <InpaintWorkbenchBody
            key={`${folderPath.trim()}|${selectedPage.page_id}|${targetLanguage}`}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            pageId={selectedPage.page_id}
            selectedPage={selectedPage}
            provider={provider}
            style={style}
            sourceLanguage={sourceLanguage}
            targetLanguage={targetLanguage}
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
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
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
  } = editor;

  const previewOptions = (
    [
      { key: "source", label: "Source", path: localArtifacts.source_image_path, category: "input" },
      { key: "detect", label: "Detect", path: localArtifacts.detect_debug_path, category: "intermediate" },
      { key: "bubble-mask", label: "Bubble mask", path: localArtifacts.bubble_mask_debug_path, category: "intermediate" },
      { key: "mask", label: "Mask", path: localArtifacts.mask_debug_path, category: "intermediate" },
      { key: "clean", label: "Clean", path: localArtifacts.clean_image_path, category: "output" },
      { key: "final", label: "Final", path: localArtifacts.final_image_path, category: "output" },
    ] satisfies PreviewOption[]
  ).filter((item) => Boolean(item.path));

  async function handleSave() {
    try {
      await saveMetadata();
      toast.success("Đã lưu metadata inpaint");
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function handleRegenerate() {
    if (!selectedPage) return;
    try {
      const result = await regenerate({
        provider,
        style,
        translateMissing: false,
        targetLanguage,
      });
      onPageBubblesChange(selectedPage.page, result.bubbles, result.artifacts.final_image_path);
      const warnings = result.warnings ?? [];
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      } else {
        toast.success("Đã tạo lại từ metadata");
      }
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  const busy = saving || regenerating || !metadata || hasJsonErrors;

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1fr)_minmax(320px,380px)]">
      <div className="min-h-0 overflow-hidden border-b border-border lg:border-b-0 lg:border-r">
        <PreviewTabs
          options={previewOptions}
          imageUrlFn={(path) => `${imageUrl(path)}&v=${artifactVersion}`}
          emptyMessage="Không có ảnh inpaint."
        />
      </div>

      <div className="flex min-h-0 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Vùng inpaint</h2>
            <p className="mt-1 text-xs text-muted-foreground">{regions.length} vùng từ metadata.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="outline" onClick={() => void handleSave()} disabled={busy}>
              {saving ? "Đang lưu" : "Save mask metadata"}
            </Button>
            <Button size="sm" onClick={() => void handleRegenerate()} disabled={busy}>
              {regenerating ? "Đang chạy" : "Tạo lại từ metadata"}
            </Button>
          </div>
        </div>

        {status ? (
          <div className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{status}</div>
        ) : null}

        {loadingMetadata ? (
          <WorkbenchMessage message="Đang tải metadata trang." />
        ) : error ? (
          <WorkbenchMessage message={error} tone="error" />
        ) : regions.length === 0 ? (
          <WorkbenchMessage message="Metadata chưa có vùng nào." />
        ) : (
          <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_auto]">
            <div className="min-h-0 overflow-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead className="sticky top-0 bg-card">
                  <tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground">
                    <th className="px-4 py-3">ID</th>
                    <th className="px-4 py-3">Loại</th>
                    <th className="px-4 py-3">State</th>
                    <th className="px-4 py-3">Tham gia inpaint</th>
                    <th className="px-4 py-3">BBox</th>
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
                      <td className="px-4 py-3 font-mono text-[11px] text-foreground">{region.id}</td>
                      <td className="px-4 py-3 text-muted-foreground">{region.type}</td>
                      <td className="px-4 py-3 text-muted-foreground">{region.processing_state ?? "ready"}</td>
                      <td className="px-4 py-3 text-muted-foreground">
                        {participatesInInpaint(region) ? "Có" : "Không"}
                      </td>
                      <td className="px-4 py-3 font-mono text-[11px] text-muted-foreground">
                        {region.bbox != null ? JSON.stringify(region.bbox) : "-"}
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
      </div>
    </div>
  );
}

function participatesInInpaint(region: Region): boolean {
  return (region.processing_state ?? "ready") === "ready"
    && String(region.type ?? "") !== "sfx"
    && Array.isArray(region.text_boxes)
    && region.text_boxes.length > 0
    && String(region.source_text ?? "").trim().length > 0;
}
