"use client";

import { useState } from "react";
import { imageUrl, PageResult, SourceLanguage, TargetLanguage } from "@/lib/api-client";

type Props = {
  page: PageResult | null | undefined;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
};

export function CompareCanvas({ page, sourceLanguage, targetLanguage }: Props) {
  return (
    <CompareCanvasBody
      key={`${page?.page_id ?? page?.image_path ?? "empty"}|${targetLanguage}`}
      page={page}
      sourceLanguage={sourceLanguage}
      targetLanguage={targetLanguage}
    />
  );
}

function CompareCanvasBody({ page, sourceLanguage, targetLanguage }: Props) {
  const [split, setSplit] = useState(50);

  if (!page || !page.image_path) {
    return (
      <div className="flex h-full items-center justify-center bg-[radial-gradient(ellipse_at_center,color-mix(in_srgb,var(--muted)_55%,transparent)_0%,transparent_70%)] p-8">
        <div className="max-w-sm rounded-lg border border-dashed border-border bg-card/70 px-10 py-12 text-center shadow-[var(--shadow-panel)] backdrop-blur-sm">
          <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
            Chưa có trang
          </p>
          <p className="mt-3 text-sm font-medium tracking-tight text-foreground">
            Chọn thư mục manga và bắt đầu dịch
          </p>
          <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
            Ảnh gốc và bản dịch sẽ hiện ở đây, kéo thanh giữa để so sánh.
          </p>
        </div>
      </div>
    );
  }

  const originalUrl = page.source_image_path
    ? imageUrl(page.source_image_path)
    : null;

  return (
    <div className="relative flex h-full items-center justify-center overflow-hidden p-8">
      <div className="relative aspect-[3/4] h-full max-h-full w-auto max-w-2xl overflow-hidden rounded-md border border-border bg-background shadow-[var(--shadow-page)]">
        {originalUrl ? (
          <div className="absolute inset-0 opacity-40 grayscale contrast-125">
            <img
              src={originalUrl}
              alt={`Gốc ${page.name}`}
              className="h-full w-full object-contain"
            />
          </div>
        ) : (
          <div className="absolute inset-0 bg-muted" aria-hidden="true" />
        )}

        <div
          className="absolute inset-0 z-10"
          style={{ clipPath: `inset(0 0 0 ${split}%)` }}
        >
          <img
            src={imageUrl(page.image_path)}
            alt={`Bản dịch ${page.name}`}
            className="h-full w-full object-contain"
          />
        </div>

        <div className="absolute left-4 top-4 z-20 rounded border border-border bg-background/80 px-2 py-1 backdrop-blur">
          <span className="font-mono text-[10px] tracking-widest text-foreground">
            GỐC ({sourceLanguage.toUpperCase()})
          </span>
        </div>
        <div className="absolute right-4 top-4 z-20 rounded border border-border bg-foreground/80 px-2 py-1 backdrop-blur">
          <span className="font-mono text-[10px] tracking-widest text-background">
            BẢN DỊCH ({targetLanguage.toUpperCase()})
          </span>
        </div>

        <input
          type="range"
          min={0}
          max={100}
          value={split}
          onChange={(event) => setSplit(Number(event.target.value))}
          aria-label="Vị trí so sánh"
          className="compare-canvas-slider absolute inset-0 z-30 h-full w-full cursor-col-resize appearance-none bg-transparent"
          style={{ margin: 0 }}
        />

      </div>

      <style>{`
        .compare-canvas-slider::-webkit-slider-thumb {
          -webkit-appearance: none;
          appearance: none;
          width: 4px;
          height: 100%;
          background: var(--foreground);
          cursor: col-resize;
          border-radius: 2px;
        }
        .compare-canvas-slider::-moz-range-thumb {
          width: 4px;
          height: 100%;
          background: var(--foreground);
          cursor: col-resize;
          border: none;
          border-radius: 2px;
        }
        .compare-canvas-slider::-webkit-slider-runnable-track {
          background: transparent;
        }
        .compare-canvas-slider::-moz-range-track {
          background: transparent;
        }
      `}</style>
    </div>
  );
}
