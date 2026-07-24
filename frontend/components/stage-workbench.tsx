"use client";

import { ReactNode, useEffect, useState } from "react";
import { getPageArtifacts, PageArtifacts, PageResult, TargetLanguage } from "@/lib/api-client";
import { WorkbenchMessage } from "@/components/ui/empty-state";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";

type StageWorkbenchProps = {
  title: string;
  description: string;
  folderPath: string;
  targetLanguage: TargetLanguage;
  selectedPage: PageResult | null;
  pages?: PageResult[];
  selectedPageIndex?: number | null;
  onSelectPage?: (index: number) => void;
  children: (data: {
    artifacts: PageArtifacts | null;
    loading: boolean;
    error: string | null;
  }) => ReactNode;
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
  children,
}: StageWorkbenchProps) {
  const emptyMessage = !folderPath.trim()
    ? "Chưa chọn thư mục."
    : !selectedPage
      ? "Chọn trang trong tab Tệp tin."
      : !selectedPage.page_id
        ? "Trang chưa có dữ liệu Phase A."
        : null;

  return (
    <div className="flex h-full flex-1 flex-col bg-background text-foreground">
      <header className="border-b border-border bg-card px-6 py-4">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="min-w-0">
            <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
              Workbench
            </p>
            <h1 className="mt-0.5 text-base font-semibold tracking-tight text-foreground">
              {title}
            </h1>
            <p className="mt-1 max-w-2xl text-sm leading-relaxed text-muted-foreground">
              {description}
            </p>
          </div>
          {pages && pages.length > 0 && onSelectPage ? (
            <label className="grid w-full max-w-xs gap-1.5">
              <span className="font-mono text-[10px] uppercase tracking-[0.12em] text-muted-foreground">
                Trang đang sửa
              </span>
              <Select
                value={selectedPageIndex == null ? "" : String(selectedPageIndex)}
                onValueChange={(value) => onSelectPage(Number(value))}
              >
                <SelectTrigger size="sm" className="w-full">
                  <SelectValue placeholder="Chọn trang" />
                </SelectTrigger>
                <SelectContent>
                  {pages.map((page, index) => (
                    <SelectItem
                      key={`${page.page}-${page.page_id ?? page.name}`}
                      value={String(index)}
                    >
                      {page.name || `Trang ${page.page}`}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </label>
          ) : null}
        </div>
      </header>

      <div className="flex min-h-0 flex-1 overflow-hidden p-3">
        <div className="flex min-h-0 flex-1 overflow-hidden rounded-md border border-border bg-card shadow-[var(--shadow-panel)]">
          {emptyMessage ? (
            <WorkbenchMessage message={emptyMessage} />
          ) : (
            <StageWorkbenchFetcher
              key={`${folderPath.trim()}|${selectedPage?.page_id ?? ""}|${targetLanguage}`}
              folderPath={folderPath.trim()}
              pageId={selectedPage!.page_id!}
              targetLanguage={targetLanguage}
            >
              {children}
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
