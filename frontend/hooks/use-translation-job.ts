"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  checkBackendHealth,
  cancelJob,
  ChapterState,
  getPhaseAChapter,
  JobEvent,
  JobKind,
  PageDiagnostics,
  PageResult,
  Provider,
  ReadingDirection,
  SourceLanguage,
  startOcrJob,
  Stage,
  startTranslateJob,
  Style,
  subscribeProgress,
  TargetLanguage,
} from "@/lib/api-client";
import { useI18n } from "@/components/i18n-provider";

const STAGE_BY_TYPE: Record<string, Stage> = {
  ocr_started: "ocr",
  inpaint_started: "inpaint",
  translate_started: "translate",
  render_started: "render",
  page_started: "render",
};

const WS_RETRY_DELAYS = [1000, 2000, 4000];

export function useTranslationJob() {
  const { t } = useI18n();
  const [jobId, setJobId] = useState<string | null>(null);
  const [jobKind, setJobKind] = useState<JobKind | null>(null);
  const [chapterState, setChapterState] = useState<ChapterState>("none");
  const [backupPath, setBackupPath] = useState<string | null>(null);
  const [events, setEvents] = useState<JobEvent[]>([]);
  const [progress, setProgress] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pages, setPages] = useState<PageResult[]>([]);
  const [editsByTarget, setEditsByTarget] = useState<
    Partial<Record<TargetLanguage, Record<number, Record<number, string>>>>
  >({});
  const [selectedPageIndex, setSelectedPageIndex] = useState<number | null>(null);
  const [stage, setStage] = useState<Stage>("idle");
  const [backendReady, setBackendReady] = useState<boolean | null>(null);
  const [backendHealthCheckAttempt, setBackendHealthCheckAttempt] = useState(0);
  const startControllerRef = useRef<AbortController | null>(null);
  const cancelControllerRef = useRef<AbortController | null>(null);
  const cancelRequestedRef = useRef(false);
  const terminalEventSeenRef = useRef(false);
  const retryTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const activeTargetLanguageRef = useRef<TargetLanguage>("vi");
  const activeOcrContextRef = useRef<{
    folderPath: string;
    targetLanguage: TargetLanguage;
  } | null>(null);
  const pagesRef = useRef<PageResult[]>([]);
  const hydrationSequenceRef = useRef(0);

  useEffect(() => {
    pagesRef.current = pages;
  }, [pages]);

  function selectPage(index: number) {
    setSelectedPageIndex(index);
  }

  const hydratePhaseA = useCallback(async (folderPath: string, targetLanguage: TargetLanguage) => {
    const sequence = ++hydrationSequenceRef.current;
    if (!folderPath.trim()) {
      setChapterState("none");
      setBackupPath(null);
      setPages([]);
      setSelectedPageIndex(null);
      return;
    }
    activeOcrContextRef.current = { folderPath: folderPath.trim(), targetLanguage };
    const chapter = await getPhaseAChapter({
      folder_path: folderPath.trim(),
      target_lang: targetLanguage,
    });
    if (sequence !== hydrationSequenceRef.current) return undefined;
    setChapterState(chapter.state);
    setBackupPath(chapter.backup_path);
    setError(chapter.warning ?? null);
    setPages(chapter.pages);
    setSelectedPageIndex((current) => {
      if (chapter.pages.length === 0) return null;
      const currentPageId = current == null ? null : pagesRef.current[current]?.page_id;
      const nextIndex = currentPageId == null
        ? -1
        : chapter.pages.findIndex((page) => page.page_id === currentPageId);
      return nextIndex >= 0 ? nextIndex : 0;
    });
    return chapter;
  }, []);

  function setBubbleEdit(
    targetLanguage: TargetLanguage,
    pageNumber: number,
    bubbleId: number,
    text: string,
  ) {
    setEditsByTarget((current) => ({
      ...current,
      [targetLanguage]: {
        ...(current[targetLanguage] ?? {}),
        [pageNumber]: {
          ...(current[targetLanguage]?.[pageNumber] ?? {}),
          [bubbleId]: text,
        },
      },
    }));
  }

  function updatePageBubbles(
    pageNumber: number,
    bubbles: PageResult["bubbles"],
    imagePath?: string | null,
    diagnostics?: PageDiagnostics | null,
  ) {
    setPages((current) =>
      current.map((page) =>
        page.page === pageNumber
          ? {
              ...page,
              bubbles,
              image_path: imagePath ?? page.image_path ?? null,
              preview_revision: imagePath ? String(Date.now()) : page.preview_revision,
              diagnostics: diagnostics === undefined ? page.diagnostics : diagnostics,
              target_language:
                diagnostics?.target_language ??
                page.target_language ??
                activeTargetLanguageRef.current,
              status: "done",
            }
          : page,
      ),
    );
    // Bubble numeric IDs are page-local and may be reassigned by re-detect.
    // Once the authoritative bubble list changes, edits keyed by the old IDs
    // must not survive and attach to unrelated new Regions.
    setEditsByTarget((current) => {
      const targetLanguage = activeTargetLanguageRef.current;
      const targetEdits = current[targetLanguage];
      if (!targetEdits || !(pageNumber in targetEdits)) return current;
      const nextTargetEdits = { ...targetEdits };
      delete nextTargetEdits[pageNumber];
      const next = { ...current, [targetLanguage]: nextTargetEdits };
      return next;
    });
  }

  function clearEdits(targetLanguage?: TargetLanguage) {
    if (!targetLanguage) {
      setEditsByTarget({});
      return;
    }
    setEditsByTarget((current) => {
      if (!(targetLanguage in current)) return current;
      const next = { ...current };
      delete next[targetLanguage];
      return next;
    });
  }

  function resetResultsForTarget(targetLanguage: TargetLanguage) {
    hydrationSequenceRef.current += 1;
    activeTargetLanguageRef.current = targetLanguage;
    setJobId(null);
    setEvents([]);
    setProgress(0);
    setError(null);
    setPages([]);
    setSelectedPageIndex(null);
    setStage("idle");
    clearEdits();
  }

  async function start(input: {
    folder_path: string;
    provider: Provider;
    style: Style;
    source_lang: SourceLanguage;
    target_lang: TargetLanguage;
    reading_direction: ReadingDirection;
    ignore_review_warnings: boolean;
  }) {
    hydrationSequenceRef.current += 1;
    startControllerRef.current?.abort();
    cancelRequestedRef.current = false;
    terminalEventSeenRef.current = false;
    activeTargetLanguageRef.current = input.target_lang;
    setJobKind("translate");
    setChapterState("running");
    setBackupPath(null);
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
      return true;
    } catch (exc) {
      if (controller.signal.aborted) return false;
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
      return false;
    } finally {
      if (startControllerRef.current === controller) {
        startControllerRef.current = null;
      }
    }
  }

  async function startOcr(input: {
    folder_path: string;
    source_lang: SourceLanguage;
    target_lang: TargetLanguage;
    reading_direction: ReadingDirection;
    ignore_review_warnings?: boolean;
    replace_existing?: boolean;
  }) {
    hydrationSequenceRef.current += 1;
    startControllerRef.current?.abort();
    cancelRequestedRef.current = false;
    terminalEventSeenRef.current = false;
    activeTargetLanguageRef.current = input.target_lang;
    activeOcrContextRef.current = {
      folderPath: input.folder_path.trim(),
      targetLanguage: input.target_lang,
    };
    setJobId(null);
    setJobKind(null);
    setChapterState("none");
    setBackupPath(null);
    setJobKind("ocr");
    setChapterState("running");
    setBackupPath(null);
    setEvents([]);
    setProgress(0);
    setError(null);
    setRunning(true);
    setPages([]);
    clearEdits();
    setSelectedPageIndex(null);
    setStage("ocr");

    const controller = new AbortController();
    startControllerRef.current = controller;
    try {
      const response = await startOcrJob(input, controller.signal);
      setJobId(response.job_id);
      return true;
    } catch (exc) {
      if (controller.signal.aborted) return false;
      setError(exc instanceof Error ? exc.message : String(exc));
      setRunning(false);
      if (exc instanceof ApiError && exc.status === 409) {
        setChapterState((current) => current === "running" ? "partial" : current);
      }
      return false;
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
          if (event.job_kind) setJobKind(event.job_kind);
          if (event.chapter_state) setChapterState(event.chapter_state);
          if (event.backup_path) setBackupPath(event.backup_path);

          const nextStage = event.type === "page_started" && event.job_kind === "ocr"
            ? "ocr"
            : STAGE_BY_TYPE[event.type];
          if (nextStage) {
            setStage(nextStage);
          }
          if (event.type === "completed") setStage("idle");

          if (event.type === "page_started" && event.page != null) {
            const eventPage = event.page;
            const eventPageName = event.page_name ?? "";
            const eventPageId = event.page_id ?? null;
            const eventTargetLanguage = event.target_language ?? activeTargetLanguageRef.current;
            setPages((current) => {
              const idx = current.findIndex((p) => p.page === eventPage);
              if (idx >= 0) {
                const next = current.slice();
                next[idx] = {
                  ...next[idx],
                  status: "running",
                  name: eventPageName || next[idx].name,
                  page_id: eventPageId ?? next[idx].page_id ?? null,
                  target_language: eventTargetLanguage,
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
                  target_language: eventTargetLanguage,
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
            const eventTargetLanguage =
              event.target_language ??
              event.diagnostics?.target_language ??
              activeTargetLanguageRef.current;
            setPages((current) => {
              const idx = current.findIndex((p) => p.page === eventPage);
              const updated: PageResult = {
                page: eventPage,
                name: eventPageName ?? (idx >= 0 ? current[idx].name : ""),
                page_id: eventPageId ?? (idx >= 0 ? current[idx].page_id ?? null : null),
                source_image_path: eventSourcePath,
                image_path: eventImagePath,
                bubbles: eventBubbles,
                diagnostics:
                  event.diagnostics ??
                  (idx >= 0 ? current[idx].diagnostics ?? null : null),
                status: "done",
                target_language: eventTargetLanguage,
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
            if ((event.job_kind ?? jobKind) === "ocr") {
              const context = activeOcrContextRef.current;
              if (context) {
                void getPhaseAChapter({
                  folder_path: context.folderPath,
                  target_lang: context.targetLanguage,
                })
                  .then((chapter) => {
                    setChapterState(chapter.state);
                    setBackupPath(chapter.backup_path);
                    setPages(chapter.pages);
                    setSelectedPageIndex((current) => {
                      if (chapter.pages.length === 0) return null;
                      const currentPageId = current == null ? null : pagesRef.current[current]?.page_id;
                      const nextIndex = currentPageId == null
                        ? -1
                        : chapter.pages.findIndex((page) => page.page_id === currentPageId);
                      return nextIndex >= 0 ? nextIndex : 0;
                    });
                  })
                  .catch(() => undefined);
              }
            }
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
            setError(t("job.disconnected"));
          }
        },
        () => {
          if (closedByCleanup || terminalEventSeenRef.current || !isJobActive()) {
            return;
          }

          if (attempts >= WS_RETRY_DELAYS.length) {
            setError(t("job.disconnected"));
            setRunning(false);
            return;
          }

          if (jobKind === "ocr") {
            const context = activeOcrContextRef.current;
            if (context) {
              void getPhaseAChapter({
                folder_path: context.folderPath,
                target_lang: context.targetLanguage,
              })
                .then((chapter) => {
                  setChapterState(chapter.state);
                  setBackupPath(chapter.backup_path);
                  setPages(chapter.pages);
                })
                .catch(() => undefined);
            }
          }

          if (retryTimeoutRef.current) {
            clearTimeout(retryTimeoutRef.current);
          }
          setError(t("job.disconnected"));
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
  }, [jobId, running, jobKind, t]);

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
    jobKind,
    chapterState,
    backupPath,
    events,
    progress,
    running,
    error,
    pages,
    editsByTarget,
    selectedPageIndex,
    stage,
    backendReady,
    start,
    startOcr,
    cancel,
    selectPage,
    setBubbleEdit,
    clearEdits,
    resetResultsForTarget,
    hydratePhaseA,
    updatePageBubbles,
    retryBackendHealthCheck,
  };
}
