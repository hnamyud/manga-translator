"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, RefreshCw, X } from "lucide-react";
import {
  ChapterReviewQueue,
  getChapterReviewQueue,
  ReviewQueueItem,
  TargetLanguage,
} from "@/lib/api-client";
import { readableReason } from "@/lib/translate-review";
import { useI18n } from "@/components/i18n-provider";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

export function ReviewQueuePanel({
  folderPath,
  targetLanguage,
  activeRegionId,
  refreshToken = 0,
  onJumpToRegion,
  onClose,
  onQueueLoaded,
}: {
  folderPath: string;
  targetLanguage: TargetLanguage;
  activeRegionId?: string | null;
  refreshToken?: number;
  onJumpToRegion: (item: ReviewQueueItem) => void;
  onClose: () => void;
  onQueueLoaded?: (queue: ChapterReviewQueue) => void;
}) {
  const { locale, t } = useI18n();
  const [queue, setQueue] = useState<ChapterReviewQueue | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    if (!folderPath.trim()) {
      setQueue({ total_review_regions: 0, pages_with_review: 0, items: [] });
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const data = await getChapterReviewQueue(folderPath.trim(), targetLanguage);
      setQueue(data);
      onQueueLoaded?.(data);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      setLoading(false);
    }
  }, [folderPath, targetLanguage, onQueueLoaded]);

  useEffect(() => {
    if (!folderPath.trim()) return;
    let cancelled = false;
    void getChapterReviewQueue(folderPath.trim(), targetLanguage)
      .then((data) => {
        if (cancelled) return;
        setQueue(data);
        setError(null);
        onQueueLoaded?.(data);
      })
      .catch((exc) => {
        if (cancelled) return;
        setError(exc instanceof Error ? exc.message : String(exc));
      });
    return () => {
      cancelled = true;
    };
  }, [folderPath, targetLanguage, refreshToken, onQueueLoaded]);

  const items = queue?.items ?? [];

  return (
    <aside
      aria-label={t("reviewQueue.title")}
      className="flex h-full w-80 shrink-0 flex-col border-l border-border bg-card"
    >
      <header className="flex h-11 shrink-0 items-center justify-between border-b border-border px-3">
        <div className="flex items-center gap-2">
          <AlertTriangle className="size-3.5 text-amber-600 dark:text-amber-400" />
          <h2 className="text-xs font-semibold tracking-tight text-foreground">
            {t("reviewQueue.title")}
          </h2>
          <Badge variant="outline" className="font-mono text-[10px]">
            {queue?.total_review_regions ?? 0}
          </Badge>
        </div>
        <div className="flex items-center gap-1">
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            onClick={() => void load()}
            disabled={loading}
            aria-label={t("reviewQueue.refresh")}
          >
            <RefreshCw className={cn("size-3.5", loading && "animate-spin")} />
          </Button>
          <Button
            type="button"
            size="icon-sm"
            variant="ghost"
            onClick={onClose}
            aria-label={t("reviewQueue.close")}
          >
            <X className="size-3.5" />
          </Button>
        </div>
      </header>

      <div className="border-b border-border bg-muted/30 px-3 py-1.5 font-mono text-[10px] text-muted-foreground">
        {t("reviewQueue.shortcutHint")}
      </div>

      <div className="min-h-0 flex-1 overflow-y-auto">
        {loading && items.length === 0 ? (
          <p className="p-4 text-xs text-muted-foreground">{t("common.loading")}</p>
        ) : error ? (
          <p className="p-4 text-xs text-destructive">{error}</p>
        ) : items.length === 0 ? (
          <p className="p-4 text-xs text-muted-foreground">{t("reviewQueue.empty")}</p>
        ) : (
          <ul className="divide-y divide-border">
            {items.map((item) => {
              const isActive = activeRegionId === item.region_id;
              return (
                <li key={`${item.page_id}:${item.region_id}`}>
                  <button
                    type="button"
                    onClick={() => onJumpToRegion(item)}
                    className={cn(
                      "w-full px-3 py-2.5 text-left transition-colors hover:bg-muted/50",
                      isActive && "bg-primary/10",
                    )}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate font-mono text-[11px] font-medium text-foreground">
                        {item.page_name} · #{item.numeric_id ?? item.region_id}
                      </span>
                      <Badge variant="outline" className="shrink-0 font-mono text-[9px]">
                        {item.type}
                      </Badge>
                    </div>
                    {item.source_text.trim() ? (
                      <p className="mt-1 line-clamp-1 text-xs text-foreground">
                        {item.source_text}
                      </p>
                    ) : null}
                    {item.translated_text.trim() ? (
                      <p className="mt-0.5 line-clamp-1 text-[11px] text-muted-foreground">
                        → {item.translated_text}
                      </p>
                    ) : null}
                    {item.review_reasons.length > 0 ? (
                      <p className="mt-1 line-clamp-1 font-mono text-[10px] text-amber-700 dark:text-amber-400">
                        {item.review_reasons.map((r) => readableReason(r, locale)).join(" · ")}
                      </p>
                    ) : null}
                  </button>
                </li>
              );
            })}
          </ul>
        )}
      </div>
    </aside>
  );
}
