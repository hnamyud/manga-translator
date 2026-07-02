"use client";

import { ReactNode, useEffect, useState } from "react";
import { getPageArtifacts, PageArtifacts, PageResult } from "@/lib/api-client";

type StageWorkbenchProps = {
  title: string;
  description: string;
  folderPath: string;
  selectedPage: PageResult | null;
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
  selectedPage,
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
      <header className="border-b border-border bg-card px-8 py-5">
        <h1 className="font-mono text-sm uppercase tracking-tight text-foreground">{title}</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted-foreground">{description}</p>
      </header>

      <div className="flex flex-1 overflow-hidden p-8">
        <div className="flex flex-1 overflow-hidden rounded-lg border border-border bg-card/40">
          {emptyMessage ? (
            <StageWorkbenchMessage message={emptyMessage} />
          ) : (
            <StageWorkbenchFetcher
              key={`${folderPath.trim()}|${selectedPage?.page_id ?? ""}`}
              folderPath={folderPath.trim()}
              pageId={selectedPage!.page_id!}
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
  children,
}: {
  folderPath: string;
  pageId: string;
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

    getPageArtifacts({ folder_path: folderPath, page_id: pageId })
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
  }, [folderPath, pageId]);

  return children({ artifacts, loading, error });
}

function StageWorkbenchMessage({
  message,
  tone = "muted",
}: {
  message: string;
  tone?: "muted" | "error";
}) {
  return (
    <div className="flex flex-1 items-center justify-center p-8">
      <div className="rounded-lg border border-dashed border-border bg-card/40 px-12 py-16 text-center">
        <p className={tone === "error" ? "text-sm text-destructive" : "text-sm text-muted-foreground"}>
          {message}
        </p>
      </div>
    </div>
  );
}
