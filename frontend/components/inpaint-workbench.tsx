"use client";

import { imageUrl, PageResult } from "@/lib/api-client";
import { StageWorkbench } from "@/components/stage-workbench";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import { PreviewTabs, type PreviewOption } from "@/components/ui/preview-tabs";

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

        if (!artifacts) {
          return <WorkbenchMessage message="Không có ảnh debug inpaint cho trang này." />;
        }

        const previewOptions = ([
          { key: "source", label: "Source", path: artifacts.source_image_path, category: "input" },
          { key: "detect", label: "Detect", path: artifacts.detect_debug_path, category: "intermediate" },
          { key: "bubble-mask", label: "Bubble mask", path: artifacts.bubble_mask_debug_path, category: "intermediate" },
          { key: "mask", label: "Mask", path: artifacts.mask_debug_path, category: "intermediate" },
          { key: "clean", label: "Clean", path: artifacts.clean_image_path, category: "output" },
          { key: "final", label: "Final", path: artifacts.final_image_path, category: "output" },
        ] satisfies PreviewOption[]).filter((item) => Boolean(item.path));

        if (previewOptions.length === 0) {
          return <WorkbenchMessage message="Không có ảnh debug inpaint cho trang này." />;
        }

        return <PreviewTabs options={previewOptions} imageUrlFn={imageUrl} />;
      }}
    </StageWorkbench>
  );
}
