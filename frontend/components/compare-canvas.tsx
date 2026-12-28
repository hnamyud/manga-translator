"use client";

import { useEffect, useRef, useState } from "react";
import { Hand, Minus, Plus, RotateCcw } from "lucide-react";
import { imageUrl, PageResult, SourceLanguage, TargetLanguage } from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import { Button } from "@/components/ui/button";
import { toggleArtworkHidden, useArtworkHidden } from "@/lib/artwork-visibility";
import { cn } from "@/lib/utils";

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
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [panMode, setPanMode] = useState(false);
  const [dragging, setDragging] = useState(false);
  const containerRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{ startX: number; startY: number; baseX: number; baseY: number } | null>(null);
  const artworkHidden = useArtworkHidden();

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    function onWheel(e: WheelEvent) {
      if (!e.ctrlKey && !e.metaKey && zoom === 1 && e.deltaY > 0) return;
      e.preventDefault();
      setZoom((current) => {
        const next = Math.min(5, Math.max(0.5, current * Math.exp(-e.deltaY * 0.0015)));
        if (next <= 1.01 && next >= 0.99) {
          setPan({ x: 0, y: 0 });
          return 1;
        }
        return next;
      });
    }
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoom]);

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

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setPanMode(false);
  };

  const dirty = zoom !== 1 || pan.x !== 0 || pan.y !== 0;

  return (
    <div
      ref={containerRef}
      className="relative flex h-full items-center justify-center overflow-hidden p-8"
      onPointerDown={(e) => {
        if (!panMode && e.button !== 1) return;
        e.preventDefault();
        dragRef.current = { startX: e.clientX, startY: e.clientY, baseX: pan.x, baseY: pan.y };
        setDragging(true);
        e.currentTarget.setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        const d = dragRef.current;
        if (!d) return;
        setPan({ x: d.baseX + e.clientX - d.startX, y: d.baseY + e.clientY - d.startY });
      }}
      onPointerUp={(e) => {
        if (!dragRef.current) return;
        dragRef.current = null;
        setDragging(false);
        try {
          e.currentTarget.releasePointerCapture(e.pointerId);
        } catch {
          // ignore
        }
      }}
      onPointerCancel={() => {
        dragRef.current = null;
        setDragging(false);
      }}
    >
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
        className={cn(
          "relative h-full max-h-full max-w-full overflow-hidden rounded-md border border-border bg-background shadow-[var(--shadow-page)]",
          panMode && (dragging ? "cursor-grabbing" : "cursor-grab"),
        )}
        style={{
          aspectRatio: ratio != null ? `${ratio}` : "3 / 4",
          width: "auto",
          transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
          transformOrigin: "center center",
        }}
      >
        {originalUrl ? (
          <div className={`absolute inset-0 opacity-40 grayscale contrast-125 ${artworkHidden ? "invisible" : ""}`}>
            <img
              src={originalUrl}
              alt={t("compare.originalAlt", { name: page.name })}
              draggable={false}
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
            draggable={false}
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
          className={cn(
            "compare-canvas-slider absolute inset-0 z-30 h-full w-full appearance-none bg-transparent",
            panMode ? "pointer-events-none" : "cursor-col-resize",
          )}
          style={{ margin: 0 }}
        />
      </div>

      <div className="absolute bottom-3 left-1/2 z-40 flex -translate-x-1/2 items-center gap-1 rounded-full border border-border bg-background/85 px-2 py-1 font-mono text-[10px] text-foreground shadow-lg backdrop-blur">
        <button
          type="button"
          onClick={() => setPanMode((v) => !v)}
          aria-pressed={panMode}
          aria-label={t("canvas.panMode")}
          className={cn(
            "flex items-center gap-1 rounded-full px-2 py-0.5",
            panMode ? "bg-primary text-primary-foreground" : "text-muted-foreground hover:text-foreground",
          )}
        >
          <Hand className="size-3" />
        </button>
        <button
          type="button"
          onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
          aria-label={t("canvas.zoomOut")}
          className="rounded-full p-1 text-muted-foreground hover:text-foreground"
        >
          <Minus className="size-3" />
        </button>
        <span className="min-w-10 text-center tabular-nums">{Math.round(zoom * 100)}%</span>
        <button
          type="button"
          onClick={() => setZoom((z) => Math.min(5, Number((z + 0.25).toFixed(2))))}
          aria-label={t("canvas.zoomIn")}
          className="rounded-full p-1 text-muted-foreground hover:text-foreground"
        >
          <Plus className="size-3" />
        </button>
        <button
          type="button"
          onClick={resetView}
          disabled={!dirty && !panMode}
          aria-label={t("canvas.resetView")}
          className="rounded-full p-1 text-muted-foreground hover:text-foreground disabled:opacity-40"
        >
          <RotateCcw className="size-3" />
        </button>
      </div>
    </div>
  );
}
