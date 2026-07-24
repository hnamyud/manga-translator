"use client";

import { useEffect, useMemo, useState } from "react";
import {
  getPageMetadata,
  imageUrl,
  PageArtifacts,
  PageMetadata,
  PageResult,
  Provider,
  ReadingDirection,
  redetectPage,
  regeneratePage,
  Region,
  savePageMetadata,
  SourceLanguage,
  Style,
  TargetLanguage,
} from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { Button } from "@/components/ui/button";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs, type PreviewOption } from "@/components/ui/preview-tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { toast } from "sonner";

type OcrWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  readingDirection: ReadingDirection;
  provider: Provider;
  style: Style;
  onPageBubblesChange: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
  ) => void;
};

export function OcrWorkbench({
  folderPath,
  selectedPage,
  sourceLanguage,
  targetLanguage,
  readingDirection,
  provider,
  style,
  onPageBubblesChange,
}: OcrWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình OCR"
      description="Xem nhanh metadata OCR, vùng nhận diện và ảnh debug cho trang đang chọn."
      folderPath={folderPath}
      targetLanguage={targetLanguage}
      selectedPage={selectedPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu OCR." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        if (!artifacts) {
          return <WorkbenchMessage message="Không tìm thấy artifact OCR." />;
        }

        return (
          <OcrWorkbenchBody
            key={`${folderPath.trim()}|${selectedPage?.page_id ?? ""}|${targetLanguage}`}
            artifacts={artifacts}
            folderPath={folderPath.trim()}
            pageId={selectedPage!.page_id!}
            pageNumber={selectedPage!.page}
            sourceLanguage={sourceLanguage}
            targetLanguage={targetLanguage}
            readingDirection={readingDirection}
            provider={provider}
            style={style}
            onPageBubblesChange={onPageBubblesChange}
          />
        );
      }}
    </StageWorkbench>
  );
}

function OcrWorkbenchBody({
  artifacts,
  folderPath,
  pageId,
  pageNumber,
  sourceLanguage,
  targetLanguage,
  readingDirection,
  provider,
  style,
  onPageBubblesChange,
}: {
  artifacts: PageArtifacts;
  folderPath: string;
  pageId: string;
  pageNumber: number;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  readingDirection: ReadingDirection;
  provider: Provider;
  style: Style;
  onPageBubblesChange: (
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
  ) => void;
}) {
  const [metadata, setMetadata] = useState<PageMetadata | null>(null);
  const [localArtifacts, setLocalArtifacts] = useState<PageArtifacts>(artifacts);
  const [selectedRegionId, setSelectedRegionId] = useState<string | null>(null);
  const [jsonDrafts, setJsonDrafts] = useState<Record<string, string>>({});
  const [jsonErrors, setJsonErrors] = useState<Record<string, string>>({});
  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [regenerating, setRegenerating] = useState(false);
  const [redetecting, setRedetecting] = useState(false);
  const [artifactVersion, setArtifactVersion] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const previewOptions = useMemo<PreviewOption[]>(
    () =>
      ([
        { key: "source", label: "Source", path: localArtifacts.source_image_path, category: "input" },
        { key: "detect", label: "Detect", path: localArtifacts.detect_debug_path, category: "intermediate" },
        { key: "bubble-mask", label: "Bubble mask", path: localArtifacts.bubble_mask_debug_path, category: "intermediate" },
        { key: "mask", label: "Mask", path: localArtifacts.mask_debug_path, category: "intermediate" },
      ] satisfies PreviewOption[]).filter((item) => Boolean(item.path)),
    [
      localArtifacts.source_image_path,
      localArtifacts.detect_debug_path,
      localArtifacts.bubble_mask_debug_path,
      localArtifacts.mask_debug_path,
    ],
  );

  useEffect(() => {
    let cancelled = false;

    getPageMetadata({ folder_path: folderPath, page_id: pageId })
      .then((result) => {
        if (cancelled) return;
        setMetadata(result);
        setSelectedRegionId(firstRegionId(result));
      })
      .catch((exc) => {
        if (cancelled) return;
        setError(exc instanceof Error ? exc.message : String(exc));
      })
      .finally(() => {
        if (cancelled) return;
        setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [folderPath, pageId]);

  const regions = Array.isArray(metadata?.regions) ? metadata.regions : [];
  const selectedRegion = regions.find((region) => String(region.id) === selectedRegionId) ?? regions[0] ?? null;
  const metadata_path = localArtifacts.metadata_path;
  const hasJsonErrors = Object.keys(jsonErrors).length > 0;

  function updateSelectedRegion(patch: Partial<Region>) {
    if (!metadata || !selectedRegion) return;

    setMetadata({
      ...metadata,
      regions: regions.map((region) => (String(region.id) === String(selectedRegion.id) ? { ...region, ...patch } : region)),
    });
  }

  async function handleJsonFieldChange(field: "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes", value: string) {
    if (!selectedRegion) return;

    setJsonDrafts((current) => ({ ...current, [`${selectedRegion.id}:${field}`]: value }));
    try {
      updateSelectedRegion({ [field]: value.trim() ? JSON.parse(value) : undefined });
      setJsonErrors((current) => {
        const next = { ...current };
        delete next[`${selectedRegion.id}:${field}`];
        return next;
      });
      setStatus(null);
    } catch {
      setJsonErrors((current) => ({
        ...current,
        [`${selectedRegion.id}:${field}`]: `${field} phải là JSON hợp lệ trước khi lưu.`,
      }));
    }
  }

  async function handleSaveMetadata() {
    if (!metadata) return;
    if (hasJsonErrors) {
      const message = "Sửa JSON không hợp lệ trước khi lưu.";
      setStatus(message);
      toast.error(message);
      return;
    }

    setSaving(true);
    setStatus(null);
    try {
      const saved = await savePageMetadata({ folder_path: folderPath, page_id: pageId, metadata });
      setMetadata(saved);
      setSelectedRegionId((current) => current ?? firstRegionId(saved));
      setJsonDrafts({});
      setJsonErrors({});
      setStatus("Đã lưu metadata.");
      toast.success("Đã lưu metadata OCR");
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      setStatus(message);
      toast.error(message);
    } finally {
      setSaving(false);
    }
  }

  async function handleRegeneratePage() {
    if (hasJsonErrors) {
      const message = "Sửa JSON không hợp lệ trước khi regenerate.";
      setStatus(message);
      toast.error(message);
      return;
    }
    setRegenerating(true);
    setStatus(null);
    try {
      const result = await regeneratePage({
        folder_path: folderPath,
        page_id: pageId,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        style,
        provider,
        translate_missing: false,
      });
      setLocalArtifacts(result.artifacts);
      const refreshed = await getPageMetadata({ folder_path: folderPath, page_id: pageId });
      setMetadata(refreshed);
      setSelectedRegionId((current) => current ?? firstRegionId(refreshed));
      setJsonDrafts({});
      setJsonErrors({});
      setArtifactVersion((current) => current + 1);
      const warnings = result.warnings ?? [];
      setStatus(warnings.length > 0 ? warnings.join(" ") : "Đã tạo lại trang từ metadata.");
      if (warnings.length > 0) {
        toast.warning(warnings.join(" "));
      } else {
        toast.success("Đã tạo lại trang từ metadata");
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      setStatus(message);
      toast.error(message);
    } finally {
      setRegenerating(false);
    }
  }

  async function handleRedetectPage() {
    const confirmed = window.confirm(
      "Chạy lại Detect + OCR sẽ thay toàn bộ vùng và bản dịch chỉnh tay của trang này. Metadata hiện tại sẽ được sao lưu. Tiếp tục?",
    );
    if (!confirmed) return;

    setRedetecting(true);
    setStatus(null);
    try {
      const result = await redetectPage({
        folder_path: folderPath,
        page_id: pageId,
        source_lang: sourceLanguage,
        reading_direction: readingDirection,
        target_lang: targetLanguage,
      });
      setLocalArtifacts(result.artifacts);
      setMetadata(result.metadata);
      setSelectedRegionId(firstReviewRegionId(result.metadata) ?? firstRegionId(result.metadata));
      onPageBubblesChange(
        pageNumber,
        result.bubbles,
        result.artifacts.final_image_path,
      );
      setJsonDrafts({});
      setJsonErrors({});
      setArtifactVersion((current) => current + 1);
      const summary = `${result.ready_count} ready · ${result.review_count} review`;
      setStatus(
        result.backup_path
          ? `Đã chạy lại Detect + OCR (${summary}). Backup: ${result.backup_path}`
          : `Đã chạy lại Detect + OCR (${summary}).`,
      );
      if (result.warnings.length > 0) {
        toast.warning(result.warnings.join(" "));
      } else {
        toast.success(`Đã chạy lại Detect + OCR: ${summary}`);
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : String(exc);
      setStatus(message);
      toast.error(message);
    } finally {
      setRedetecting(false);
    }
  }

  if (loading) {
    return <WorkbenchMessage message="Đang tải dữ liệu OCR." />;
  }

  if (error) {
    return <WorkbenchMessage message={error} tone="error" />;
  }

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1fr)_minmax(320px,380px)]">
      <div className="min-h-0 overflow-hidden border-b border-border lg:border-b-0 lg:border-r">
        <PreviewTabs
          options={previewOptions}
          imageUrlFn={(path) => `${imageUrl(path)}&v=${artifactVersion}`}
          emptyMessage="Không có ảnh xem trước OCR."
        />
      </div>

      <div className="flex min-h-0 flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Vùng OCR</h2>
            <p className="mt-1 text-xs text-muted-foreground">{regions.length} vùng từ metadata.</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <Button size="sm" variant="outline" onClick={handleSaveMetadata} disabled={saving || regenerating || redetecting || !metadata || hasJsonErrors}>
              {saving ? "Đang lưu" : "Save metadata"}
            </Button>
            <Button size="sm" variant="outline" onClick={handleRegeneratePage} disabled={saving || regenerating || redetecting || !metadata || hasJsonErrors}>
              {regenerating ? "Đang chạy" : "Tạo lại từ metadata"}
            </Button>
            <Button size="sm" onClick={handleRedetectPage} disabled={saving || regenerating || redetecting || !metadata}>
              {redetecting ? "Đang detect" : "Chạy lại Detect + OCR"}
            </Button>
          </div>
        </div>

        {status ? (
          <div className="border-b border-border px-4 py-2 text-xs text-muted-foreground">{status}</div>
        ) : null}

        {regions.length === 0 ? (
          <WorkbenchMessage message="Metadata OCR chưa có vùng nào." />
        ) : (
          <div className="grid min-h-0 flex-1 grid-rows-[minmax(0,1fr)_auto]">
            <div className="min-h-0 overflow-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 bg-card">
                <tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground">
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Loại</th>
                  <th className="px-4 py-3">State</th>
                  <th className="px-4 py-3">Text</th>
                  <th className="px-4 py-3">Conf</th>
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
                    <td className="px-4 py-3 text-foreground">{region.source_text?.trim() || "-"}</td>
                    <td className="px-4 py-3 text-muted-foreground">
                      {typeof region.confidence === "number" ? region.confidence.toFixed(3) : "-"}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-muted-foreground">
                      {region.bbox != null ? JSON.stringify(region.bbox) : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            </div>
            <RegionEditor
              region={selectedRegion}
              jsonDrafts={jsonDrafts}
              jsonErrors={jsonErrors}
              metadataPath={metadata_path}
              onTextChange={(sourceText) => updateSelectedRegion({ source_text: sourceText })}
              onTypeChange={(type) => updateSelectedRegion({ type })}
              onProcessingStateChange={(processingState) => updateSelectedRegion({
                processing_state: processingState,
                review_reasons: processingState === "ready" ? [] : (selectedRegion?.review_reasons ?? []),
              })}
              onJsonChange={handleJsonFieldChange}
            />
          </div>
        )}
      </div>
    </div>
  );
}

function RegionEditor({
  region,
  jsonDrafts,
  jsonErrors,
  metadataPath,
  onTextChange,
  onTypeChange,
  onProcessingStateChange,
  onJsonChange,
}: {
  region: Region | null;
  jsonDrafts: Record<string, string>;
  jsonErrors: Record<string, string>;
  metadataPath: string | null;
  onTextChange: (sourceText: string) => void;
  onTypeChange: (type: string) => void;
  onProcessingStateChange: (state: "ready" | "review") => void;
  onJsonChange: (field: "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes", value: string) => void;
}) {
  if (!region) {
    return null;
  }

  return (
    <section className="border-t border-border bg-background/80 p-4">
      <div className="mb-3 flex items-center justify-between gap-3">
        <div className="min-w-0">
          <h3 className="truncate font-mono text-xs uppercase tracking-tight text-foreground">Sửa vùng {region.id}</h3>
          <p className="truncate text-[11px] text-muted-foreground">{metadataPath ?? "Metadata API"}</p>
        </div>
        <div className="flex gap-2">
          <Select value={String(region.type ?? "dialogue")} onValueChange={onTypeChange}>
            <SelectTrigger size="sm" className="w-32"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="dialogue">dialogue</SelectItem>
              <SelectItem value="ambient">ambient</SelectItem>
              <SelectItem value="sfx">sfx</SelectItem>
            </SelectContent>
          </Select>
          <Select value={region.processing_state ?? "ready"} onValueChange={(value) => onProcessingStateChange(value as "ready" | "review")}>
            <SelectTrigger size="sm" className="w-28"><SelectValue /></SelectTrigger>
            <SelectContent>
              <SelectItem value="ready">ready</SelectItem>
              <SelectItem value="review">review</SelectItem>
            </SelectContent>
          </Select>
        </div>
      </div>

      <div className="grid gap-3">
        <label className="grid gap-1 text-xs text-muted-foreground">
          <span>source_text</span>
          <Textarea
            value={String(region.source_text ?? "")}
            onChange={(event) => onTextChange(event.target.value)}
            className="min-h-20 resize-y font-mono text-xs"
          />
          <span className="text-[11px]">Review: {(region.review_reasons ?? []).join(", ") || "không"}.</span>
        </label>
        <div className="grid gap-3 md:grid-cols-4">
          <JsonField
            field="bbox"
            value={region.bbox}
            draft={jsonDrafts[`${region.id}:bbox`]}
            error={jsonErrors[`${region.id}:bbox`]}
            onChange={onJsonChange}
          />
          <JsonField
            field="bubble_bbox"
            value={region.bubble_bbox}
            draft={jsonDrafts[`${region.id}:bubble_bbox`]}
            error={jsonErrors[`${region.id}:bubble_bbox`]}
            onChange={onJsonChange}
          />
          <JsonField
            field="render_polygon"
            value={region.render_polygon}
            draft={jsonDrafts[`${region.id}:render_polygon`]}
            error={jsonErrors[`${region.id}:render_polygon`]}
            onChange={onJsonChange}
          />
          <JsonField
            field="text_boxes"
            value={region.text_boxes}
            draft={jsonDrafts[`${region.id}:text_boxes`]}
            error={jsonErrors[`${region.id}:text_boxes`]}
            onChange={onJsonChange}
          />
        </div>
      </div>
    </section>
  );
}

function JsonField({
  field,
  value,
  draft,
  error,
  onChange,
}: {
  field: "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes";
  value: unknown;
  draft?: string;
  error?: string;
  onChange: (field: "bbox" | "bubble_bbox" | "render_polygon" | "text_boxes", value: string) => void;
}) {
  return (
    <label className="grid min-w-0 gap-1 text-xs text-muted-foreground">
      <span className="truncate">{field}</span>
      <Textarea
        value={draft ?? formatJson(value)}
        onChange={(event) => onChange(field, event.target.value)}
        className={cn("min-h-16 resize-y font-mono text-[11px]", error ? "border-destructive" : "")}
        spellCheck={false}
      />
      {error ? <span className="text-[11px] text-destructive">{error}</span> : null}
    </label>
  );
}

function formatJson(value: unknown): string {
  if (value == null) return "";
  return JSON.stringify(value, null, 2);
}

function firstRegionId(metadata: PageMetadata): string | null {
  const first = Array.isArray(metadata.regions) ? metadata.regions[0] : null;
  return first ? String(first.id) : null;
}

function firstReviewRegionId(metadata: PageMetadata): string | null {
  const regions = Array.isArray(metadata.regions) ? metadata.regions : [];
  const firstReview = regions.find((region) => region.processing_state === "review");
  return firstReview ? String(firstReview.id) : null;
}
