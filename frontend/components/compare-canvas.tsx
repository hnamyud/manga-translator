"use client";

import { useState } from "react";
import { imageUrl, PageResult, SourceLanguage, TargetLanguage } from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import { Button } from "@/components/ui/button";
import { toggleArtworkHidden, useArtworkHidden } from "@/lib/artwork-visibility";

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
  const { t } = useI18n();
  const [split, setSplit] = useState(50);
  const [ratio, setRatio] = useState<number | null>(null);
  const artworkHidden = useArtworkHidden();

  if (!page || !page.image_path) {
    return (
      <div className="flex h-full items-center justify-center bg-[radial-gradient(ellipse_at_center,color-mix(in_srgb,var(--muted)_55%,transparent)_0%,transparent_70%)] p-8">
        <div className="max-w-sm rounded-lg border border-dashed border-border bg-card/70 px-10 py-12 text-center shadow-[var(--shadow-panel)] backdrop-blur-sm">
          <p className="font-mono text-[10px] uppercase tracking-[0.16em] text-muted-foreground">
            {t("compare.emptyTitle")}
          </p>
          <p className="mt-3 text-sm font-medium tracking-tight text-foreground">
            {t("compare.emptyAction")}
          </p>
          <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">
            {t("compare.emptyDescription")}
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
      <Button
        type="button"
        size="sm"
        variant="outline"
        className="absolute right-4 top-4 z-40 bg-background"
        aria-pressed={artworkHidden}
        onClick={toggleArtworkHidden}
      >
        {t(artworkHidden ? "preview.showArtwork" : "preview.hideArtwork")}
      </Button>
      <div
        className="relative h-full max-h-full max-w-full overflow-hidden rounded-md border border-border bg-background shadow-[var(--shadow-page)]"
        style={{ aspectRatio: ratio != null ? `${ratio}` : "3 / 4", width: "auto" }}
      >
        {originalUrl ? (
          <div className={`absolute inset-0 opacity-40 grayscale contrast-125 ${artworkHidden ? "invisible" : ""}`}>
            <img
              src={originalUrl}
              alt={t("compare.originalAlt", { name: page.name })}
              className="h-full w-full object-contain"
            />
          </div>
        ) : (
          <div className="absolute inset-0 bg-muted" aria-hidden="true" />
        )}

        <div
          className={`absolute inset-0 z-10 ${artworkHidden ? "invisible" : ""}`}
          style={{ clipPath: `inset(0 0 0 ${split}%)` }}
        >
          <img
            src={imageUrl(page.image_path, page.preview_revision)}
            alt={t("compare.translatedAlt", { name: page.name })}
            className="h-full w-full object-contain"
            onLoad={(event) => {
              const img = event.currentTarget;
              setRatio(img.naturalWidth / img.naturalHeight);
            }}
          />
        </div>

        {artworkHidden ? (
          <div className="pointer-events-none absolute inset-0 z-[15] grid place-items-center bg-background text-sm text-muted-foreground">
            {t("preview.artworkHidden")}
          </div>
        ) : null}

        <div className="absolute left-4 top-4 z-20 rounded border border-border bg-background/80 px-2 py-1 backdrop-blur">
          <span className="font-mono text-[10px] tracking-widest text-foreground">
            {t("compare.original", { language: sourceLanguage.toUpperCase() })}
          </span>
        </div>
        <div className="absolute right-4 top-4 z-20 rounded border border-border bg-foreground/80 px-2 py-1 backdrop-blur">
          <span className="font-mono text-[10px] tracking-widest text-background">
            {t("compare.translated", { language: targetLanguage.toUpperCase() })}
          </span>
        </div>

        <input
          type="range"
          min={0}
          max={100}
          value={split}
          onChange={(event) => setSplit(Number(event.target.value))}
          aria-label={t("compare.position")}
          className="compare-canvas-slider absolute inset-0 z-30 h-full w-full cursor-col-resize appearance-none bg-transparent"
          style={{ margin: 0 }}
        />

      </div>

    </div>
  );
}
