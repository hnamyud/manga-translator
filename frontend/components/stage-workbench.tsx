"use client";

import { ReactNode, useEffect, useState } from "react";
import { getPageArtifacts, PageArtifacts, PageResult, TargetLanguage } from "@/lib/api-client";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import type { PreviewOption } from "@/components/ui/preview-tabs";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useI18n } from "@/components/i18n-provider";

export type PreviewKey = "source" | "detect" | "bubble-mask" | "mask" | "clean" | "final";

export function buildPreviewOptions(
  artifacts: PageArtifacts,
  keys: PreviewKey[],
  labels?: Partial<Record<PreviewKey, string>>,
): PreviewOption[] {
  const all: Record<PreviewKey, PreviewOption> = {
    source: { key: "source", label: labels?.source ?? "Source", path: artifacts.source_image_path, category: "input" },
    detect: { key: "detect", label: labels?.detect ?? "Detect", path: artifacts.detect_debug_path, category: "intermediate" },
    "bubble-mask": { key: "bubble-mask", label: labels?.["bubble-mask"] ?? "Bubble mask", path: artifacts.bubble_mask_debug_path, category: "intermediate" },
    mask: { key: "mask", label: labels?.mask ?? "Mask", path: artifacts.mask_debug_path, category: "intermediate" },
    clean: { key: "clean", label: labels?.clean ?? "Clean", path: artifacts.clean_image_path, category: "output" },
    final: { key: "final", label: labels?.final ?? "Final", path: artifacts.final_image_path, category: "output" },
  };
  return keys.map((key) => all[key]).filter((option) => Boolean(option.path));
}

type StageWorkbenchProps = {
  title: string;
  description: string;
  folderPath: string;
  targetLanguage: TargetLanguage;
  selectedPage: PageResult | null;
  pages?: PageResult[];
  selectedPageIndex?: number | null;
  onSelectPage?: (index: number) => void;
  headerActions?: ReactNode;
  /** Tắt page selector mặc định của header khi workbench tự render trong controls. */
  hidePageSelector?: boolean;
  refreshKey?: string | number;
  loadingMessage?: string;
  emptyArtifactMessage?: string;
  emptyArtifactNode?: ReactNode;
  children: (data: { artifacts: PageArtifacts }) => ReactNode;
};

export function StageWorkbench({
  title,
  description,
  folderPath,
  targetLanguage,
  selectedPage,
  pages,
  selectedPageIndex,
  onSelectPage,
  headerActions,
  hidePageSelector,
  refreshKey,
  loadingMessage,
  emptyArtifactMessage,
  emptyArtifactNode,
  children,
}: StageWorkbenchProps) {
  const { t } = useI18n();
  const resolvedLoadingMessage = loadingMessage ?? t("stage.loading");
  const emptyMessage = !folderPath.trim()
    ? t("stage.noFolder")
    : !selectedPage
      ? t("stage.noPage")
      : !selectedPage.page_id
        ? t("stage.noPhaseA")
        : null;

  return (
    <div className="flex h-full flex-1 flex-col bg-background text-foreground">
      <header className="border-b border-border bg-card px-6 py-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="min-w-0">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
              {t("stage.workbench")}
            </p>
            <h1 className="mt-0.5 text-base font-semibold tracking-tight text-foreground">
              {title}
            </h1>
            <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted-foreground">
              {description}
            </p>
          </div>
          <div className="flex w-full flex-wrap items-end justify-end gap-3 xl:w-auto">
            {headerActions}
            {!hidePageSelector && pages && pages.length > 0 && onSelectPage ? (
              <label className="grid w-full min-w-48 max-w-xs gap-1.5">
                <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                  {t("stage.editingPage")}
                </span>
                <PageSelector
                  pages={pages}
                  selectedPageIndex={selectedPageIndex ?? null}
                  onSelectPage={onSelectPage}
                />
              </label>
            ) : null}
          </div>
        </div>
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden p-3">
        <div className="flex min-h-0 flex-1 overflow-hidden rounded-md border border-border bg-card shadow-[var(--shadow-panel)]">
          {emptyMessage ? (
            <WorkbenchMessage message={emptyMessage} />
          ) : (
            <StageWorkbenchFetcher
              key={`${folderPath.trim()}|${selectedPage?.page_id ?? ""}|${targetLanguage}|${refreshKey ?? ""}`}
              folderPath={folderPath.trim()}
              pageId={selectedPage!.page_id!}
              targetLanguage={targetLanguage}
            >
              {({ artifacts, loading, error }) => {
                if (loading) return <WorkbenchMessage message={resolvedLoadingMessage} />;
                if (error) return <WorkbenchMessage message={error} tone="error" />;
                if (!artifacts) {
                  return (
                    emptyArtifactNode ?? (
                      <WorkbenchMessage
                        message={emptyArtifactMessage ?? t("stage.noArtifact")}
                      />
                    )
                  );
                }
                return children({ artifacts });
              }}
            </StageWorkbenchFetcher>
          )}
        </div>
      </div>
    </div>
  );
}

function StageWorkbenchFetcher({
  folderPath,
  pageId,
  targetLanguage,
  children,
}: {
  folderPath: string;
  pageId: string;
  targetLanguage: TargetLanguage;
  children: (data: {
    artifacts: PageArtifacts | null;
    loading: boolean;
    error: string | null;
  }) => ReactNode;
}) {
  const [artifacts, setArtifacts] = useState<PageArtifacts | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    getPageArtifacts({
      folder_path: folderPath,
      page_id: pageId,
      target_lang: targetLanguage,
    })
      .then((result) => {
        if (cancelled) return;
        setArtifacts(result);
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
  }, [folderPath, pageId, targetLanguage]);

  return children({ artifacts, loading, error });
}

export function PageSelector({
  pages,
  selectedPageIndex,
  onSelectPage,
  className = "w-full",
}: {
  pages: PageResult[];
  selectedPageIndex: number | null;
  onSelectPage: (index: number) => void;
  className?: string;
}) {
  const { t } = useI18n();
  return (
    <Select
      value={selectedPageIndex == null ? "" : String(selectedPageIndex)}
      onValueChange={(value) => onSelectPage(Number(value))}
    >
      <SelectTrigger size="sm" className={className} aria-label={t("stage.editingPage")}>
        <SelectValue placeholder={t("stage.selectPage")} />
      </SelectTrigger>
      <SelectContent>
        {pages.map((page, index) => (
          <SelectItem
            key={`${page.page}-${page.page_id ?? page.name}`}
            value={String(index)}
          >
            {page.name || t("sidebar.page", { page: page.page })}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  );
}
