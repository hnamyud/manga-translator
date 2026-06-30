"use client";

import { useEffect, useState } from "react";
import { imageUrl, PageResult } from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

type InpaintWorkbenchProps = {
  folderPath: string;
  selectedPage: PageResult | null;
};

export function InpaintWorkbench({ folderPath, selectedPage }: InpaintWorkbenchProps) {
  return (
    <StageWorkbench
      title="Quy trình Inpaint"
      description="Xem ảnh debug detect, mask, clean và ảnh final cho trang đang chọn. MVP chỉ hỗ trợ xem và so sánh ảnh."
      folderPath={folderPath}
      selectedPage={selectedPage}
    >
      {({ artifacts, loading, error }) => {
        if (loading) {
          return <WorkbenchMessage message="Đang tải dữ liệu inpaint." />;
        }

        if (error) {
          return <WorkbenchMessage message={error} tone="error" />;
        }

        const previewOptions = [
          { key: "detect", label: "Detect debug", path: artifacts?.detect_debug_path },
          { key: "mask", label: "Mask debug", path: artifacts?.mask_debug_path },
          { key: "clean", label: "Clean image", path: artifacts?.clean_image_path },
          { key: "final", label: "Final image", path: artifacts?.final_image_path },
        ].filter((item) => Boolean(item.path));

        if (previewOptions.length === 0) {
          return <WorkbenchMessage message="Không có ảnh debug inpaint cho trang này." />;
        }

        return <InpaintWorkbenchBody previewOptions={previewOptions} />;
      }}
    </StageWorkbench>
  );
}

function InpaintWorkbenchBody({
  previewOptions,
}: {
  previewOptions: Array<{
    key: string;
    label: string;
    path: string | null | undefined;
  }>;
}) {
  const [previewTab, setPreviewTab] = useState(previewOptions[0]?.key ?? "none");

  useEffect(() => {
    if (!previewOptions.some((item) => item.key === previewTab)) {
      setPreviewTab(previewOptions[0]?.key ?? "none");
    }
  }, [previewOptions, previewTab]);

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col">
      <div className="border-b border-border px-4 py-3">
        <Tabs value={previewTab} onValueChange={setPreviewTab} className="gap-0">
          <TabsList variant="line" className="flex w-full flex-wrap justify-start gap-2">
            {previewOptions.map((item) => (
              <TabsTrigger key={item.key} value={item.key}>
                {item.label}
              </TabsTrigger>
            ))}
          </TabsList>
          {previewOptions.map((item) => (
            <TabsContent key={item.key} value={item.key} className="m-0">
              <div className="mt-4 flex h-[calc(100vh-24rem)] min-h-[320px] items-center justify-center rounded-lg border border-border bg-muted/20 p-4 sm:p-6">
                <img
                  src={imageUrl(item.path!)}
                  alt={item.label}
                  className="max-h-full w-full rounded border border-border bg-background object-contain"
                />
              </div>
            </TabsContent>
          ))}
        </Tabs>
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
