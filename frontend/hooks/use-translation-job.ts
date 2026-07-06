"use client";

import { useEffect, useRef, useState } from "react";
import {
  checkBackendHealth,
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

const WS_RETRY_DELAYS = [1000, 2000, 4000];

export function useTranslationJob() {
  const [jobId, setJobId] = useState<string | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [progress, setProgress] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pages, setPages] = useState<PageResult[]>([]);
  const [editsByPage, setEditsByPage] = useState<Record<number, Record<number, string>>>({});
  const [selectedPageIndex, setSelectedPageIndex] = useState<number | null>(null);
  const [stage, setStage] = useState<Stage>("idle");
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [backendHealthCheckAttempt, setBackendHealthCheckAttempt] = useState(0);
  const startControllerRef = useRef<AbortController | null>(null);
  const cancelControllerRef = useRef<AbortController | null>(null);
  const cancelRequestedRef = useRef(false);
  const terminalEventSeenRef = useRef(false);
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  function selectPage(index: number) {
    setSelectedPageIndex(index);
  }

  function setBubbleEdit(pageNumber: number, bubbleId: number, text: string) {
    setEditsByPage((current) => ({
      ...current,
      [pageNumber]: {
        ...current[pageNumber],
        [bubbleId]: text,
      },
    }));
  }

  function updatePageBubbles(pageNumber: number, bubbles: PageResult["bubbles"], imagePath?: string | null) {
    setPages((current) =>
      current.map((page) =>
        page.page === pageNumber
          ? {
              ...page,
              bubbles,
              image_path: imagePath ?? page.image_path ?? null,
              status: "done",
            }
          : page,
      ),
    );
  }

  function clearEdits() {
    setEditsByPage({});
  }

  async function start(input: { folder_path: string; provider: Provider; style: Style }) {
    startControllerRef.current?.abort();
    cancelRequestedRef.current = false;
    terminalEventSeenRef.current = false;
    setJobId(null);
    setEvents([]);
    setProgress(0);
    setError(null);
    setRunning(true);
    setPages([]);
    clearEdits();
    setSelectedPageIndex(null);
    setStage("idle");

    const controller = new AbortController();
    startControllerRef.current = controller;

    try {
      const response = await startTranslateJob(input, controller.signal);
      setJobId(response.job_id);
    } catch (exc) {
      if (controller.signal.aborted) return;
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
    } finally {
      if (startControllerRef.current === controller) {
        startControllerRef.current = null;
      }
    }
  }

  async function cancel() {
    if (!jobId) return;
    cancelRequestedRef.current = true;
    if (retryTimeoutRef.current) {
      clearTimeout(retryTimeoutRef.current);
      retryTimeoutRef.current = null;
    }
    cancelControllerRef.current?.abort();
    const controller = new AbortController();
    cancelControllerRef.current = controller;
    try {
      await cancelJob(jobId, controller.signal);
      setRunning(false);
    } catch (exc) {
      if (controller.signal.aborted) return;
      cancelRequestedRef.current = false;
      setError(exc instanceof Error ? exc.message : String(exc));
    } finally {
      if (cancelControllerRef.current === controller) {
        cancelControllerRef.current = null;
      }
    }
  }

  function retryBackendHealthCheck() {
    setBackendReady(null);
    setBackendHealthCheckAttempt((current) => current + 1);
  }

  useEffect(() => {
    let cancelled = false;
    let controller: AbortController | null = new AbortController();

    async function pollHealth() {
      const startedAt = Date.now();
      setBackendReady(null);

      while (!cancelled && Date.now() - startedAt < 20000) {
        try {
          const ready = await checkBackendHealth(controller?.signal);
          if (ready) {
            setBackendReady(true);
            return;
          }
        } catch {
          if (controller?.signal.aborted) return;
        }

        await new Promise((resolve) => window.setTimeout(resolve, 500));
        if (controller?.signal.aborted) return;
        controller = new AbortController();
      }

      if (!cancelled) {
        setBackendReady(false);
      }
    }

    void pollHealth();

    return () => {
      cancelled = true;
      controller?.abort();
    };
  }, [backendHealthCheckAttempt]);

  useEffect(() => {
    if (!jobId) return;

    let cancelled = false;
    let attempts = 0;
    let closedByCleanup = false;

    const isJobActive = () => !cancelled && running && !cancelRequestedRef.current;

    const connect = () => {
      if (!isJobActive()) return () => {};

      return subscribeProgress(
        jobId,
        (event) => {
          if (retryTimeoutRef.current) {
            clearTimeout(retryTimeoutRef.current);
            retryTimeoutRef.current = null;
          }
          attempts = 0;
          setEvents((current) => [...current, event]);
          setProgress(event.progress);

          const nextStage = STAGE_BY_TYPE[event.type];
          if (nextStage) {
            setStage(nextStage);
          }
          if (event.type === "completed") setStage("idle");

          if (event.type === "page_started" && event.page != null) {
            const eventPage = event.page;
            const eventPageName = event.page_name ?? "";
            const eventPageId = event.page_id ?? null;
            setPages((current) => {
              const idx = current.findIndex((p) => p.page === eventPage);
              if (idx >= 0) {
                const next = current.slice();
                next[idx] = {
                  ...next[idx],
                  status: "running",
                  name: eventPageName || next[idx].name,
                  page_id: eventPageId ?? next[idx].page_id ?? null,
                };
                return next;
              }
              return [
                ...current,
                {
                  page: eventPage,
                  name: eventPageName,
                  page_id: eventPageId,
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
            const eventPageId = event.page_id ?? null;
            const eventSourcePath = event.source_image_path ?? null;
            const eventImagePath = event.image_path ?? null;
            const eventBubbles = event.bubbles ?? [];
            setPages((current) => {
              const idx = current.findIndex((p) => p.page === eventPage);
              const updated: PageResult = {
                page: eventPage,
                name: eventPageName ?? (idx >= 0 ? current[idx].name : ""),
                page_id: eventPageId ?? (idx >= 0 ? current[idx].page_id ?? null : null),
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
            cancelRequestedRef.current = false;
            terminalEventSeenRef.current = true;
            setRunning(false);
          }

          if (event.type === "failed") {
            setError(event.message);
          }
        },
        (errorEvent) => {
          if (cancelled) return;
          setError(errorEvent instanceof Error ? errorEvent.message : String(errorEvent));
        },
        () => {
          if (!cancelled) {
            setError("Mất kết nối tới backend");
          }
        },
        () => {
          if (closedByCleanup || terminalEventSeenRef.current || !isJobActive()) {
            return;
          }

          if (attempts >= WS_RETRY_DELAYS.length) {
            setError("Mất kết nối tới backend");
            setRunning(false);
            return;
          }

          if (retryTimeoutRef.current) {
            clearTimeout(retryTimeoutRef.current);
          }
          setError("Mất kết nối tới backend");
          retryTimeoutRef.current = setTimeout(() => {
            retryTimeoutRef.current = null;
            attempts += 1;
            cleanupSocket = connect();
          }, WS_RETRY_DELAYS[attempts]);
        },
      );
    };

    let cleanupSocket = connect();

    return () => {
      cancelled = true;
      closedByCleanup = true;
      if (retryTimeoutRef.current) {
        clearTimeout(retryTimeoutRef.current);
        retryTimeoutRef.current = null;
      }
      cleanupSocket();
    };
  }, [jobId, running]);

  useEffect(() => {
    return () => {
      startControllerRef.current?.abort();
      cancelControllerRef.current?.abort();
      if (retryTimeoutRef.current) {
        clearTimeout(retryTimeoutRef.current);
        retryTimeoutRef.current = null;
      }
    };
  }, []);

  return {
    jobId,
    events,
    progress,
    running,
    error,
    pages,
    editsByPage,
    selectedPageIndex,
    stage,
    backendReady,
    start,
    cancel,
    selectPage,
    setBubbleEdit,
    clearEdits,
    updatePageBubbles,
    retryBackendHealthCheck,
  };
}
