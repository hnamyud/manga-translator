"use client";

import { useMemo, useState } from "react";
import { toast } from "sonner";
import { FolderOpen, Play, RefreshCw, Square } from "lucide-react";
import { usePageMetadataEditor } from "@/hooks/use-page-metadata-editor";
import {
  BubbleTranslation,
  ChapterState,
  imageUrl,
  PageArtifacts,
  PageResult,
  ReadingDirection,
  redetectPage,
  Region,
  SourceLanguage,
  TargetLanguage,
  TargetLanguageOption,
} from "@/lib/api-client";
import { StageWorkbench, buildPreviewOptions } from "@/components/stage-workbench";
import { Button } from "@/components/ui/button";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs } from "@/components/ui/preview-tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";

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
  const [ignoreReviewWarnings, setIgnoreReviewWarnings] = useState(false);
  const [artifactEpoch, setArtifactEpoch] = useState(0);

  async function pickFolder() {
    try {
      const mod = await import("@tauri-apps/plugin-dialog");
      const selected = await mod.open({ directory: true, multiple: false, title: "Chọn thư mục manga" });
      if (typeof selected === "string") onFolderPathChange(selected);
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function start() {
    if (!folderPath.trim()) {
      toast.error("Chọn thư mục manga trước khi chạy OCR.");
      return;
    }
    const replacing = chapterState !== "none";
    if (replacing && !window.confirm("Chạy lại Phase A sẽ sao lưu metadata hiện tại, xóa bản dịch tay và ẩn các ảnh dịch cũ. Tiếp tục?")) {
      return;
    }
    const started = await onStartOcr(replacing, ignoreReviewWarnings);
    if (started) setArtifactEpoch((current) => current + 1);
  }

  const controls = (
    <div className="flex min-w-0 flex-1 flex-wrap items-end justify-end gap-2 xl:flex-none">
      <label className="grid min-w-44 flex-1 gap-1 xl:w-56 xl:flex-none">
        <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">Nguồn</span>
        <div className="flex gap-1.5">
          <input
            value={folderPath}
            onChange={(event) => onFolderPathChange(event.target.value)}
            disabled={running}
            placeholder="D:\\Manga\\Chapter01"
            className="h-8 min-w-0 flex-1 rounded-md border border-input bg-background px-2 text-xs text-foreground shadow-xs outline-none focus-visible:border-ring focus-visible:ring-3 focus-visible:ring-ring/50"
          />
          <Button type="button" size="icon-sm" variant="outline" onClick={() => void pickFolder()} disabled={running} aria-label="Chọn thư mục">
            <FolderOpen className="size-3.5" />
          </Button>
        </div>
      </label>
      <Select value={sourceLanguage} onValueChange={(value) => onSourceLanguageChange(value as SourceLanguage)} disabled={running}>
        <SelectTrigger size="sm" className="w-28" aria-label="Ngôn ngữ nguồn"><SelectValue /></SelectTrigger>
        <SelectContent>
          <SelectItem value="ja">Nhật</SelectItem>
          <SelectItem value="en">Anh</SelectItem>
          <SelectItem value="ko">Hàn</SelectItem>
          <SelectItem value="zh">Trung</SelectItem>
        </SelectContent>
      </Select>
      <Select value={readingDirection} onValueChange={(value) => onReadingDirectionChange(value as ReadingDirection)} disabled={running}>
        <SelectTrigger size="sm" className="w-28" aria-label="Chiều đọc"><SelectValue /></SelectTrigger>
        <SelectContent><SelectItem value="rtl">Phải → trái</SelectItem><SelectItem value="ltr">Trái → phải</SelectItem></SelectContent>
      </Select>
      <Select value={targetLanguage} onValueChange={(value) => onTargetLanguageChange(value as TargetLanguage)} disabled={running}>
        <SelectTrigger size="sm" className="w-28" aria-label="Ngôn ngữ dịch tay"><SelectValue /></SelectTrigger>
        <SelectContent>{targetLanguageOptions.map((language) => <SelectItem key={language.code} value={language.code}>{language.label}</SelectItem>)}</SelectContent>
      </Select>
      <label className="flex max-w-48 items-center gap-1.5 text-[11px] text-muted-foreground">
        <input type="checkbox" checked={ignoreReviewWarnings} onChange={(event) => setIgnoreReviewWarnings(event.target.checked)} disabled={running} className="size-3.5 accent-amber-600" />
        Bỏ qua review an toàn
      </label>
      {running ? (
        <Button type="button" size="sm" variant="outline" onClick={onCancel}><Square className="size-3" />Hủy</Button>
      ) : (
        <Button type="button" size="sm" onClick={() => void start()}><Play className="size-3" />Chạy Phase A</Button>
      )}
    </div>
  );

  return (
    <StageWorkbench
      title="Quy trình OCR"
      description="Chạy Phase A (detect, OCR, mask và inpaint), sau đó rà soát OCR hoặc nhập bản dịch tay trước khi render ở tab Dịch thuật."
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
      pages={pages}
      selectedPageIndex={selectedPageIndex}
      onSelectPage={onSelectPage}
      headerActions={controls}
      refreshKey={artifactEpoch}
      loadingMessage="Đang tải dữ liệu OCR."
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
  return (
    <div className="flex h-full min-h-0 flex-1 items-center justify-center p-6">
      <div className="max-w-md rounded-md border border-dashed border-border bg-background/60 px-6 py-5 text-center">
        <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">Phase A · {chapterState}</p>
        <p className="mt-2 text-sm text-foreground">Chọn thư mục và chạy Phase A để bắt đầu OCR.</p>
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
  const editor = usePageMetadataEditor({ folderPath, pageId: page.page_id!, initialArtifacts: artifacts, sourceLanguage });
  const [redetecting, setRedetecting] = useState(false);
  const previewOptions = useMemo(
    () => buildPreviewOptions(editor.artifacts, ["source", "detect", "bubble-mask", "mask", "clean"]),
    [editor.artifacts],
  );
  const busy = editor.saving || editor.loadingMetadata || editor.hasJsonErrors || redetecting;

  async function save() {
    try {
      const saved = await editor.saveMetadata();
      if (saved) onPageBubblesChange(page.page, metadataBubbles(saved.regions ?? [], sourceLanguage, targetLanguage), editor.artifacts.clean_image_path);
      toast.success("Đã lưu OCR và bản dịch tay");
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    }
  }

  async function rerunPhaseA() {
    if (batchRunning || !window.confirm("Chạy lại Phase A cho trang này sẽ sao lưu metadata và xóa bản dịch tay. Tiếp tục?")) return;
    setRedetecting(true);
    try {
      const result = await redetectPage({ folder_path: folderPath, page_id: page.page_id!, source_lang: sourceLanguage, reading_direction: readingDirection, target_lang: targetLanguage });
      onPageBubblesChange(page.page, result.bubbles, result.artifacts.clean_image_path);
      toast.success(`Đã chạy lại Phase A · ${result.ready_count} ready · ${result.review_count} review`);
      onRedetected();
    } catch (exc) {
      toast.error(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setRedetecting(false);
    }
  }

  return (
    <div className="workbench-container min-h-0 flex-1 overflow-auto">
      <div className="workbench-layout min-h-full">
        <section className="flex min-h-0 flex-col overflow-hidden border-b border-border workbench-preview">
          <PreviewTabs options={previewOptions} imageUrlFn={(path) => `${imageUrl(path)}&v=${editor.artifactVersion}`} emptyMessage="Không có ảnh OCR." />
        </section>
        <aside className="flex min-h-0 flex-col overflow-hidden bg-card/20 workbench-inspector">
          <header className="flex shrink-0 flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
            <div><h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Vùng OCR</h2><p className="mt-1 text-xs text-muted-foreground">{editor.regions.length} vùng · dịch tay {targetLanguage.toUpperCase()}</p></div>
            <div className="flex flex-wrap gap-2">
              <Button size="sm" variant="outline" onClick={() => void save()} disabled={busy}>{editor.saving ? "Đang lưu" : "Lưu metadata"}</Button>
              <Button size="sm" variant="outline" onClick={() => void rerunPhaseA()} disabled={busy || batchRunning} title={batchRunning ? "Đợi job OCR toàn chapter hoàn tất" : undefined}><RefreshCw className={cn("size-3", redetecting && "animate-spin")} />Chạy lại Phase A</Button>
            </div>
          </header>
          {editor.status ? <p className="shrink-0 border-b border-border px-4 py-2 text-xs text-muted-foreground">{editor.status}</p> : null}
          {editor.loadingMetadata ? <WorkbenchMessage message="Đang tải metadata trang." /> : editor.error ? <WorkbenchMessage message={editor.error} tone="error" /> : editor.regions.length === 0 ? <WorkbenchMessage message="Trang này chưa có vùng OCR." /> : (
            <div className="grid min-h-0 flex-1 grid-rows-[minmax(9rem,2fr)_minmax(12rem,3fr)]">
              <RegionTable regions={editor.regions} selectedId={editor.selectedRegionId} onSelect={editor.setSelectedRegionId} targetLanguage={targetLanguage} />
              <OcrRegionEditor region={editor.selectedRegion} targetLanguage={targetLanguage} jsonDrafts={editor.jsonDrafts} jsonErrors={editor.jsonErrors} onTextChange={(sourceText) => editor.updateSelectedRegion({ source_text: sourceText })} onTranslationChange={(text) => editor.selectedRegion && editor.updateRegionTranslation(editor.selectedRegion.id, targetLanguage, text)} onTypeChange={(type) => editor.updateSelectedRegion({ type })} onStateChange={(processingState) => editor.updateSelectedRegion({ processing_state: processingState, review_reasons: processingState === "ready" ? [] : (editor.selectedRegion?.review_reasons ?? []) })} onJsonChange={(field, value) => editor.selectedRegion && editor.updateJsonField(editor.selectedRegion.id, field, value)} />
            </div>
          )}
        </aside>
      </div>
    </div>
  );
}

function RegionTable({ regions, selectedId, onSelect, targetLanguage }: { regions: Region[]; selectedId: string | null; onSelect: (id: string) => void; targetLanguage: TargetLanguage }) {
  return <div className="min-h-0 overflow-auto border-b border-border"><table className="w-full table-fixed border-collapse text-left text-xs"><thead className="sticky top-0 bg-card"><tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground"><th className="w-20 px-3 py-2">ID</th><th className="w-20 px-3 py-2">Loại</th><th className="w-20 px-3 py-2">State</th><th className="px-3 py-2">OCR</th><th className="w-16 px-3 py-2">Dịch</th></tr></thead><tbody>{regions.map((region, index) => <tr key={region.id} onClick={() => onSelect(String(region.id))} className={cn("cursor-pointer border-b border-border align-top hover:bg-muted/30", String(region.id) === String(selectedId) ? "bg-primary/10" : index % 2 === 0 ? "bg-background" : "bg-muted/10")}><td className="truncate px-3 py-2 font-mono text-[11px]">{region.id}</td><td className="px-3 py-2 text-muted-foreground">{region.type}</td><td className="px-3 py-2 text-muted-foreground">{region.processing_state ?? "ready"}</td><td className="truncate px-3 py-2">{region.source_text?.trim() || "-"}</td><td className="px-3 py-2">{String(region.translations?.[targetLanguage] ?? "").trim() ? "Có" : "-"}</td></tr>)}</tbody></table></div>;
}

function OcrRegionEditor({ region, targetLanguage, jsonDrafts, jsonErrors, onTextChange, onTranslationChange, onTypeChange, onStateChange, onJsonChange }: { region: Region | null; targetLanguage: TargetLanguage; jsonDrafts: Record<string, string>; jsonErrors: Record<string, string>; onTextChange: (value: string) => void; onTranslationChange: (value: string) => void; onTypeChange: (value: string) => void; onStateChange: (value: "ready" | "review") => void; onJsonChange: (field: JsonField, value: string) => void }) {
  if (!region) return null;
  return <section className="min-h-0 overflow-auto bg-background/60 p-4"><div className="mb-3 flex flex-wrap items-start justify-between gap-3"><div><h3 className="font-mono text-xs uppercase tracking-tight text-foreground">Sửa vùng {region.id}</h3><p className="mt-1 text-[11px] text-muted-foreground">Sửa OCR và bản dịch tay; render thực hiện ở tab Dịch thuật.</p></div><div className="grid grid-cols-2 gap-2"><Select value={String(region.type ?? "dialogue")} onValueChange={onTypeChange}><SelectTrigger size="sm" className="w-full"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="dialogue">dialogue</SelectItem><SelectItem value="ambient">ambient</SelectItem><SelectItem value="sfx">sfx</SelectItem></SelectContent></Select><Select value={region.processing_state ?? "ready"} onValueChange={(value) => onStateChange(value as "ready" | "review")}><SelectTrigger size="sm" className="w-full"><SelectValue /></SelectTrigger><SelectContent><SelectItem value="ready">ready</SelectItem><SelectItem value="review">review</SelectItem></SelectContent></Select></div></div><div className="grid gap-3"><label className="grid gap-1 text-xs text-muted-foreground"><span>source_text</span><Textarea value={String(region.source_text ?? "")} onChange={(event) => onTextChange(event.target.value)} className="field-sizing-fixed min-h-24 resize-y font-mono text-xs" /><span className="text-[11px]">Review: {(region.review_reasons ?? []).join(", ") || "không"}.</span></label><label className="grid gap-1 text-xs text-muted-foreground"><span>Bản dịch tay · {targetLanguage.toUpperCase()}</span><Textarea value={String(region.translations?.[targetLanguage] ?? "")} onChange={(event) => onTranslationChange(event.target.value)} className="field-sizing-fixed min-h-24 resize-y font-mono text-xs" /></label><details className="rounded-md border border-border bg-card/40 p-3"><summary className="cursor-pointer font-mono text-[11px] uppercase tracking-wide text-muted-foreground">Metadata nâng cao</summary><div className="metadata-auto-grid mt-3">{(["bbox", "bubble_bbox", "render_polygon", "text_boxes"] as JsonField[]).map((field) => <JsonFieldEditor key={field} field={field} value={region[field]} draft={jsonDrafts[`${region.id}:${field}`]} error={jsonErrors[`${region.id}:${field}`]} onChange={onJsonChange} />)}</div></details></div></section>;
}

type JsonField = "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes";
function JsonFieldEditor({ field, value, draft, error, onChange }: { field: JsonField; value: unknown; draft?: string; error?: string; onChange: (field: JsonField, value: string) => void }) {
  return <label className="grid min-w-0 gap-1 text-xs text-muted-foreground"><span className="truncate">{field}</span><Textarea value={draft ?? (value == null ? "" : JSON.stringify(value, null, 2))} onChange={(event) => onChange(field, event.target.value)} spellCheck={false} className={cn("field-sizing-fixed h-24 min-h-24 resize-y overflow-auto font-mono text-[11px]", error && "border-destructive")} />{error ? <span className="text-[11px] text-destructive">{error}</span> : null}</label>;
}

function metadataBubbles(regions: Region[], sourceLanguage: SourceLanguage, targetLanguage: TargetLanguage): BubbleTranslation[] {
  return regions.map((region, index) => ({ id: Number(region.numeric_id ?? index + 1), source_text: String(region.source_text ?? ""), translated_text: String(region.translations?.[targetLanguage] ?? ""), source_language: sourceLanguage, target_language: targetLanguage }));
}
