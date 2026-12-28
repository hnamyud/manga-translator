"use client";

import { useRef, useState } from "react";
import { Layers, Play, Square, Trash2 } from "lucide-react";
import {
  cancelJob,
  ProjectSummary,
  Provider,
  ReadingDirection,
  SourceLanguage,
  startTranslateJob,
  Style,
  subscribeProgress,
  TargetLanguage,
} from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";

export type BatchItemStatus = "queued" | "running" | "done" | "failed" | "cancelled";

type BatchEntry = {
  project: ProjectSummary;
  status: BatchItemStatus;
  progress: number;
  message: string;
};

export function BatchQueuePanel({
  selectedProjects,
  provider,
  style,
  sourceLanguage,
  targetLanguage,
  readingDirection,
  onClearSelection,
  onRemoveProject,
  onBatchComplete,
}: {
  selectedProjects: ProjectSummary[];
  provider: Provider;
  style: Style;
  sourceLanguage: SourceLanguage;
  targetLanguage: TargetLanguage;
  readingDirection: ReadingDirection;
  onClearSelection: () => void;
  onRemoveProject: (id: string) => void;
  onBatchComplete?: () => void;
}) {
  const { t } = useI18n();
  const [running, setRunning] = useState(false);
  const [entries, setEntries] = useState<Record<string, BatchEntry>>({});
  const cancelFlagRef = useRef(false);
  const activeJobIdRef = useRef<string | null>(null);
  const activeUnsubRef = useRef<(() => void) | null>(null);

  if (selectedProjects.length === 0 && !running) {
    return null;
  }

  function runSingleChapter(project: ProjectSummary): Promise<BatchItemStatus> {
    return new Promise((resolve) => {
      startTranslateJob({
        folder_path: project.folder_path,
        provider,
        style,
        source_lang: sourceLanguage,
        target_lang: targetLanguage,
        reading_direction: readingDirection,
      })
        .then(({ job_id }) => {
          activeJobIdRef.current = job_id;
          let settled = false;
          const finish = (status: BatchItemStatus, message: string) => {
            if (settled) return;
            settled = true;
            activeUnsubRef.current?.();
            activeUnsubRef.current = null;
            activeJobIdRef.current = null;
            setEntries((prev) => ({
              ...prev,
              [project.id]: {
                project,
                status,
                progress: status === "done" ? 1 : prev[project.id]?.progress ?? 0,
                message,
              },
            }));
            resolve(status);
          };

          activeUnsubRef.current = subscribeProgress(
            job_id,
            (event) => {
              setEntries((prev) => ({
                ...prev,
                [project.id]: {
                  project,
                  status: "running",
                  progress: event.progress ?? 0,
                  message: event.message ?? "",
                },
              }));
              if (event.type === "completed") finish("done", event.message || "Done");
              if (event.type === "failed") finish("failed", event.error || event.message || "Failed");
              if (event.type === "cancelled") finish("cancelled", event.message || "Cancelled");
            },
            () => finish("failed", "WebSocket error"),
          );
        })
        .catch((exc) => {
          const message = exc instanceof Error ? exc.message : String(exc);
          setEntries((prev) => ({
            ...prev,
            [project.id]: { project, status: "failed", progress: 0, message },
          }));
          resolve("failed");
        });
    });
  }

  async function handleStartBatch() {
    if (running || selectedProjects.length === 0) return;
    cancelFlagRef.current = false;
    setRunning(true);
    const initial: Record<string, BatchEntry> = {};
    for (const p of selectedProjects) {
      initial[p.id] = { project: p, status: "queued", progress: 0, message: "" };
    }
    setEntries(initial);

    for (const project of selectedProjects) {
      if (cancelFlagRef.current) {
        setEntries((prev) => ({
          ...prev,
          [project.id]: { project, status: "cancelled", progress: 0, message: "" },
        }));
        continue;
      }
      setEntries((prev) => ({
        ...prev,
        [project.id]: { project, status: "running", progress: 0, message: t("batchQueue.starting") },
      }));
      await runSingleChapter(project);
    }

    setRunning(false);
    onBatchComplete?.();
  }

  async function handleCancel() {
    cancelFlagRef.current = true;
    const jobId = activeJobIdRef.current;
    if (jobId) {
      await cancelJob(jobId).catch(() => undefined);
    }
  }

  return (
    <section className="rounded-lg border border-border bg-card p-4 shadow-[var(--shadow-panel)]">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Layers className="size-4 text-primary" />
          <h2 className="text-sm font-semibold tracking-tight text-foreground">
            {t("batchQueue.title", { count: selectedProjects.length })}
          </h2>
          <Badge variant="outline" className="font-mono text-[10px]">
            {sourceLanguage.toUpperCase()} → {targetLanguage.toUpperCase()} · {provider}
          </Badge>
        </div>
        <div className="flex items-center gap-2">
          {running ? (
            <Button type="button" size="sm" variant="outline" onClick={() => void handleCancel()}>
              <Square className="size-3.5" />
              {t("common.cancel")}
            </Button>
          ) : (
            <>
              <Button type="button" size="sm" variant="ghost" onClick={onClearSelection}>
                {t("batchQueue.clear")}
              </Button>
              <Button type="button" size="sm" onClick={() => void handleStartBatch()}>
                <Play className="size-3.5" />
                {t("batchQueue.start")}
              </Button>
            </>
          )}
        </div>
      </div>

      <ul className="mt-3 divide-y divide-border rounded-md border border-border">
        {selectedProjects.map((project) => {
          const entry = entries[project.id];
          const status = entry?.status ?? "queued";
          const pct = Math.round((entry?.progress ?? 0) * 100);
          return (
            <li key={project.id} className="flex items-center justify-between gap-3 px-3 py-2 text-xs">
              <div className="min-w-0 flex-1">
                <p className="truncate font-medium text-foreground">{project.name}</p>
                {entry?.message ? (
                  <p className="truncate font-mono text-[10px] text-muted-foreground">
                    {entry.message}
                  </p>
                ) : null}
                {status === "running" ? (
                  <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-muted">
                    <div
                      className="h-full bg-primary transition-all"
                      style={{ width: `${Math.max(4, pct)}%` }}
                    />
                  </div>
                ) : null}
              </div>
              <div className="flex items-center gap-2">
                <Badge
                  variant={
                    status === "done"
                      ? "secondary"
                      : status === "failed"
                        ? "destructive"
                        : "outline"
                  }
                  className="font-mono text-[10px]"
                >
                  {status === "running" ? `${pct}%` : t(`batchQueue.status.${status}`)}
                </Badge>
                {!running ? (
                  <button
                    type="button"
                    onClick={() => onRemoveProject(project.id)}
                    aria-label={t("batchQueue.remove")}
                    className="rounded p-1 text-muted-foreground hover:bg-muted hover:text-foreground"
                  >
                    <Trash2 className="size-3.5" />
                  </button>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
