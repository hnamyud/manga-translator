"use client";

import { useEffect, useState } from "react";
import { downloadUrl, imageUrl, PageResult } from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { cn } from "@/lib/utils";

type OcrWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
};

type OcrMetadata = {
  regions?: OcrRegion[];
};

type OcrRegion = {
  id: string;
  type: string;
  source_text?: string;
  confidence?: number;
  bbox?: number[];
};

export function OcrWorkbench({ folderPath, selectedPage }: OcrWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình OCR"
      description="Xem nhanh metadata OCR, vùng nhận diện và ảnh debug cho trang đang chọn."
      folderPath={folderPath}
      selectedPage={selectedPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu OCR." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        if (!artifacts?.metadata_path) {
          return <WorkbenchMessage message="Không tìm thấy metadata OCR." />;
        }

        return <OcrWorkbenchBody artifacts={artifacts} />;
      }}
    </StageWorkbench>
  );
}

function OcrWorkbenchBody({
  artifacts,
}: {
  artifacts: {
    metadata_path: string;
    detect_debug_path: string | null;
    mask_debug_path: string | null;
    source_image_path: string | null;
  };
}) {
  const [metadata, setMetadata] = useState<OcrMetadata | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [previewTab, setPreviewTab] = useState<string>("none");

  useEffect(() => {
    let cancelled = false;

    setMetadata(null);
    setLoading(true);
    setError(null);

    fetch(downloadUrl(artifacts.metadata_path))
      .then(async (res) => {
        if (!res.ok) {
          throw new Error(`Không thể tải metadata OCR (${res.status}).`);
        }
        return (await res.json()) as OcrMetadata;
      })
      .then((result) => {
        if (cancelled) return;
        setMetadata(result);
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
  }, [artifacts.metadata_path]);

  const previewOptions = [
    { key: "detect", label: "Detect debug", path: artifacts.detect_debug_path },
    { key: "mask", label: "Mask debug", path: artifacts.mask_debug_path },
    { key: "source", label: "Ảnh gốc", path: artifacts.source_image_path },
  ].filter((item) => Boolean(item.path));

  const defaultPreview = previewOptions[0]?.key ?? "none";
  const regions = Array.isArray(metadata?.regions) ? metadata.regions : [];

  useEffect(() => {
    if (!previewOptions.some((item) => item.key === previewTab)) {
      setPreviewTab(defaultPreview);
    }
  }, [defaultPreview, previewOptions, previewTab]);

  if (loading) {
    return <WorkbenchMessage message="Đang tải dữ liệu OCR." />;
  }

  if (error) {
    return <WorkbenchMessage message={error} tone="error" />;
  }

  return (
    <div className="grid h-full flex-1 gap-0 lg:grid-cols-[minmax(0,1.15fr)_minmax(340px,0.85fr)]">
      <div className="border-b border-border lg:border-b-0 lg:border-r">
        {previewOptions.length > 0 ? (
          <Tabs value={previewTab} onValueChange={setPreviewTab} className="h-full gap-0">
            <div className="border-b border-border p-4">
              <TabsList variant="line">
                {previewOptions.map((item) => (
                  <TabsTrigger key={item.key} value={item.key}>
                    {item.label}
                  </TabsTrigger>
                ))}
              </TabsList>
            </div>
            {previewOptions.map((item) => (
              <TabsContent key={item.key} value={item.key} className="m-0 h-full">
                <div className="flex h-full items-center justify-center bg-muted/20 p-4">
                  <img
                    src={imageUrl(item.path!)}
                    alt={item.label}
                    className="max-h-full w-full rounded border border-border object-contain bg-background"
                  />
                </div>
              </TabsContent>
            ))}
          </Tabs>
        ) : (
          <WorkbenchMessage message="Không có ảnh xem trước OCR." />
        )}
      </div>

      <div className="flex min-h-0 flex-col">
        <div className="flex items-center justify-between border-b border-border px-4 py-3">
          <div>
            <h2 className="font-mono text-xs uppercase tracking-tight text-foreground">Vùng OCR</h2>
            <p className="mt-1 text-xs text-muted-foreground">{regions.length} vùng từ metadata.</p>
          </div>
        </div>

        {regions.length === 0 ? (
          <WorkbenchMessage message="Metadata OCR chưa có vùng nào." />
        ) : (
          <div className="min-h-0 flex-1 overflow-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead className="sticky top-0 bg-card">
                <tr className="border-b border-border font-mono uppercase tracking-wide text-muted-foreground">
                  <th className="px-4 py-3">ID</th>
                  <th className="px-4 py-3">Loại</th>
                  <th className="px-4 py-3">Text</th>
                  <th className="px-4 py-3">Conf</th>
                  <th className="px-4 py-3">BBox</th>
                </tr>
              </thead>
              <tbody>
                {regions.map((region, index) => (
                  <tr
                    key={region.id}
                    className={cn("border-b border-border align-top", index % 2 === 0 ? "bg-background" : "bg-muted/10")}
                  >
                    <td className="px-4 py-3 font-mono text-[11px] text-foreground">{region.id}</td>
                    <td className="px-4 py-3 text-muted-foreground">{region.type}</td>
                    <td className="px-4 py-3 text-foreground">{region.source_text?.trim() || "-"}</td>
                    <td className="px-4 py-3 text-muted-foreground">
                      {typeof region.confidence === "number" ? region.confidence.toFixed(3) : "-"}
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-muted-foreground">
                      {Array.isArray(region.bbox) ? JSON.stringify(region.bbox) : "-"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

function WorkbenchMessage({
  message,
  tone = "muted",
}: {
  message: string;
  tone?: "muted" | "error";
}) {
  return (
    <div className="flex flex-1 items-center justify-center p-8">
      <div className="rounded-lg border border-dashed border-border bg-card/40 px-8 py-10 text-center">
        <p className={tone === "error" ? "text-sm text-destructive" : "text-sm text-muted-foreground"}>
          {message}
        </p>
      </div>
    </div>
  );
}
