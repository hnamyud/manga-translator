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
  const [artifacts, setArtifacts] = useState<PageArtifacts | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const trimmedFolderPath = folderPath.trim();

    if (!trimmedFolderPath || !selectedPage || !selectedPage.page_id) {
      setArtifacts(null);
      setLoading(false);
      setError(null);
      return;
    }

    let cancelled = false;

    setLoading(true);
    setError(null);

    getPageArtifacts({
      folder_path: trimmedFolderPath,
      page_id: selectedPage.page_id,
    })
      .then((result) => {
        if (cancelled) return;
        setArtifacts(result);
      })
      .catch((exc) => {
        if (cancelled) return;
        setArtifacts(null);
        setError(exc instanceof Error ? exc.message : String(exc));
      })
      .finally(() => {
        if (cancelled) return;
        setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [folderPath, selectedPage]);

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
          ) : loading ? (
            <StageWorkbenchMessage message="Đang tải dữ liệu trang." />
          ) : error ? (
            <StageWorkbenchMessage message={error} tone="error" />
          ) : (
            children({ artifacts, loading, error })
          )}
        </div>
      </div>
    </div>
  );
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
