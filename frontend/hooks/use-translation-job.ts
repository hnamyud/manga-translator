"use client";

import { useEffect, useMemo, useState } from "react";
import {
  cancelJob,
  JobEvent,
  PageResult,
  Provider,
  Stage,
  startTranslateJob,
  Style,
  subscribeProgress,
} from "@/lib/api-client";

const STAGE_BY_TYPE: Record<string, Stage> = {
  ocr_started: "ocr",
  inpaint_started: "inpaint",
  translate_started: "translate",
  render_started: "render",
  page_started: "render",
};

export function useTranslationJob() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [images, setImages] = useState<string[]>([]);
  const [progress, setProgress] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pages, setPages] = useState<PageResult[]>([]);
  const [selectedPageIndex, setSelectedPageIndex] = useState<number | null>(null);
  const [stage, setStage] = useState<Stage>("idle");

  const selectedPage = useMemo<PageResult | undefined>(() => {
    if (selectedPageIndex == null) return undefined;
    return pages[selectedPageIndex];
  }, [pages, selectedPageIndex]);

  function selectPage(index: number) {
    setSelectedPageIndex(index);
  }

  async function start(input: { folder_path: string; provider: Provider; style: Style }) {
    setJobId(null);
    setEvents([]);
    setImages([]);
    setProgress(0);
    setError(null);
    setRunning(true);
    setPages([]);
    setSelectedPageIndex(null);
    setStage("idle");

    try {
      const response = await startTranslateJob(input);
      setJobId(response.job_id);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
    }
  }

  async function cancel() {
    if (!jobId) return;
    try {
      await cancelJob(jobId);
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
    }
  }

  useEffect(() => {
    if (!jobId) return;

    return subscribeProgress(
      jobId,
      (event) => {
        setEvents((current) => [...current, event]);
        setProgress(event.progress);

        if (event.image_path) {
          setImages((current) => [...current, event.image_path as string]);
        }

        const nextStage = STAGE_BY_TYPE[event.type];
        if (nextStage) {
          setStage(nextStage);
        }
        if (event.type === "completed") setStage("idle");

        if (event.type === "page_started" && event.page != null) {
          const eventPage = event.page;
          const eventPageName = event.page_name ?? "";
          setPages((current) => {
            const idx = current.findIndex((p) => p.page === eventPage);
            if (idx >= 0) {
              const next = current.slice();
              next[idx] = {
                ...next[idx],
                status: "running",
                name: eventPageName || next[idx].name,
              };
              return next;
            }
            return [
              ...current,
              {
                page: eventPage,
                name: eventPageName,
                source_image_path: null,
                image_path: null,
                bubbles: [],
                status: "running",
              },
            ];
          });
          setSelectedPageIndex((current) =>
            current == null ? eventPage - 1 : current,
          );
        }

        if (event.type === "page_done" && event.page != null) {
          const eventPage = event.page;
          const eventPageName = event.page_name;
          const eventSourcePath = event.source_image_path ?? null;
          const eventImagePath = event.image_path ?? null;
          const eventBubbles = event.bubbles ?? [];
          setPages((current) => {
            const idx = current.findIndex((p) => p.page === eventPage);
            const updated: PageResult = {
              page: eventPage,
              name: eventPageName ?? (idx >= 0 ? current[idx].name : ""),
              source_image_path: eventSourcePath,
              image_path: eventImagePath,
              bubbles: eventBubbles,
              status: "done",
            };
            if (idx >= 0) {
              const next = current.slice();
              next[idx] = updated;
              return next;
            }
            return [...current, updated];
          });
        }

        if (event.type === "failed" && event.page != null) {
          const eventPage = event.page;
          setPages((current) => {
            const idx = current.findIndex((p) => p.page === eventPage);
            if (idx >= 0) {
              const next = current.slice();
              next[idx] = { ...next[idx], status: "failed" };
              return next;
            }
            return current;
          });
        }

        if (event.type === "completed" || event.type === "cancelled" || event.type === "failed") {
          setRunning(false);
        }

        if (event.type === "failed") {
          setError(event.message);
        }
      },
      (error) => {
        setError(error instanceof Error ? error.message : String(error));
        setRunning(false);
      },
    );
  }, [jobId]);

  return {
    jobId,
    events,
    images,
    progress,
    running,
    error,
    pages,
    selectedPageIndex,
    selectedPage,
    stage,
    start,
    cancel,
    selectPage,
  };
}
