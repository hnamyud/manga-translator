"use client";

import { toast } from "sonner";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import {
  imageUrl,
  PageArtifacts,
  PageResult,
  Provider,
  Region,
  Style,
} from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";

type TranslateWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  editsByPage: Record<number, Record<number, string>>;
  onEditBubble: (pageNumber: number, bubbleId: number, text: string) => void;
  provider: Provider;
  style: Style;
  modelName: string;
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
};

export function TranslateWorkbench({
  folderPath,
  selectedPage,
  pages,
  selectedPageIndex,
  onSelectPage,
  provider,
  style,
  modelName,
  onPageBubblesChange,
}: TranslateWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình Dịch"
      description="Xem ảnh final, đối chiếu hội thoại gốc, chỉnh sửa và lưu bản dịch qua metadata cho trang đang chọn."
      folderPath={folderPath}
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
            key={`${folderPath.trim()}|${selectedPage.page_id}`}
            selectedPage={selectedPage}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            pageId={selectedPage.page_id}
            provider={provider}
            style={style}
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
  modelName,
  onPageBubblesChange,
}: {
  selectedPage: PageResult;
  artifacts: PageArtifacts;
  folderPath: string;
  pageId: string;
  provider: Provider;
  style: Style;
  modelName: string;
  onPageBubblesChange: (pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) => void;
}) {
  const editor = usePageMetadataEditor({ folderPath, pageId, initialArtifacts: artifacts });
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
      const result = await regenerate({ provider, style, translateMissing });
      onPageBubblesChange(selectedPage.page, result.bubbles, result.artifacts.final_image_path);
      toast.success(translateMissing ? "Đã dịch phần thiếu và render lại" : "Đã render lại trang");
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
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Danh sách bubble</h2>
            <p className="mt-1 text-xs text-muted-foreground">{regions.length} vùng từ metadata.</p>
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

        {status ? (
          <div className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{status}</div>
        ) : null}

        {loadingMetadata ? (
          <WorkbenchMessage message="Đang tải metadata trang." />
        ) : error ? (
          <WorkbenchMessage message={error} tone="error" />
        ) : regions.length === 0 ? (
          <WorkbenchMessage message="Trang này chưa có vùng nào trong metadata." />
        ) : (
          <div className="min-h-0 flex-1 overflow-auto p-4">
            <div className="space-y-4">
              {regions.map((region) => (
                <RegionCard
                  key={region.id}
                  region={region}
                  onChange={(text) => updateRegionTranslation(region.id, "vi", text)}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

function RegionCard({
  region,
  onChange,
}: {
  region: Region;
  onChange: (text: string) => void;
}) {
  const text = String(region.translations?.vi ?? "");
  const label = region.numeric_id ?? region.id;

  return (
    <section className="rounded-lg border border-border bg-background/70 p-4">
      <div className="mb-3 flex items-center justify-between gap-3">
        <span className="font-mono text-[11px] uppercase tracking-widest text-muted-foreground">
          Bubble #{label}
        </span>
      </div>

      <div className="space-y-3">
        <div className="space-y-1">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">JP</p>
          <p className="whitespace-pre-wrap text-sm leading-6 text-foreground">
            {region.source_text?.trim() || "-"}
          </p>
        </div>

        <div className="space-y-1">
          <p className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground">VI</p>
          <Textarea
            aria-label={`Bản dịch cho bubble ${label}`}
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
